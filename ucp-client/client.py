"""UCP client (platform) for the stores in merchants.json, and the backend of ucp-frontend.

On startup it opens an ngrok tunnel so the stores can fetch our UCP profile, then reads
each store's /.well-known/ucp to find its MCP endpoint (merchants.py). Every store call
goes through call_mcp(), which adds meta.ucp-agent (and an idempotency key where UCP
requires one), logs the call and records it in the exchange log.

Each user logs in with an account from the app_user table (auth.py) and gets a token. The
endpoints marked (auth) below need it as `Authorization: Bearer <token>`, and act on
the buyer profile belonging to that user - their own name, email and market
preferences are what reach the stores over UCP.

    GET  /profile.json                our UCP platform profile
    POST /api/login                   log in, returns a token
    POST /api/logout                  (auth) invalidate the token
    GET  /api/me                      (auth) who the token belongs to
    GET  /api/profile                 (auth) get this user's buyer profile
    PATCH /api/profile                (auth) update this user's buyer or market preferences
    GET  /api/auto-detect-location    (auth) geolocate the request IP for profile autofill
    POST /api/chat                    (auth) one chat turn (agent.py + shop.py)
    POST /api/checkout/details        (auth) the checkout card's delivery details form
    POST /api/checkout/start          (auth) a cart card's Checkout button, for one store
    GET  /api/health                  status of this client and the stores
    GET  /api/merchants               the stores, their categories and what discovery found
    GET  /api/exchanges               recent store calls (exchange log)
    DELETE /api/exchanges
    POST /api/mcp/catalog/...         direct catalog, cart and checkout calls to one store,
    POST /api/mcp/cart/...            chosen with ?merchant=<id> (default pier1)
    POST /api/mcp/checkout/...

Run:  uv run python client.py
"""

import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from mcp import Client
from mcp_types import TextContent
from pydantic import BaseModel
from pyngrok import ngrok
from pyngrok.exception import PyngrokNgrokHTTPError
from ucp_sdk.models.schemas.shopping.cart_create_request import CartCreateRequest
from ucp_sdk.models.schemas.shopping.cart_update_request import CartUpdateRequest
from ucp_sdk.models.schemas.shopping.catalog_lookup import GetProductRequest, LookupRequest
from ucp_sdk.models.schemas.shopping.catalog_search import SearchRequest
# from ucp_sdk.models.schemas.shopping.checkout_complete_request import CheckoutCompleteRequest  # payment, switched off
from ucp_sdk.models.schemas.shopping.checkout_create_request import CheckoutCreateRequest
from ucp_sdk.models.schemas.shopping.checkout_update_request import CheckoutUpdateRequest
from ucp_sdk.models.schemas.shopping.types.line_item_create_request import LineItemCreateRequest

import auth
from agent import Agent
from merchants import Merchant, Registry
from profile_store import get_profile, init_db, update_profile
from shop import Shop

import geoip2.database
from babel.numbers import get_territory_currencies
from geoip2.errors import AddressNotFoundError

load_dotenv()
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
_raw_db_path = Path(os.getenv("GEOIP_DB_PATH", "data/GeoLite2-City.mmdb"))
GEOIP_DB_PATH = _raw_db_path if _raw_db_path.is_absolute() else BASE_DIR / _raw_db_path

try:
    _geo_reader: geoip2.database.Reader | None = (
        geoip2.database.Reader(str(GEOIP_DB_PATH)) if GEOIP_DB_PATH.exists() else None
    )
    if _geo_reader is None:
        logger.warning("Geolocation unavailable: GeoLite2 database not found at %s", GEOIP_DB_PATH)
except Exception as exc:
    logger.warning("Geolocation unavailable: failed to open GeoLite2 database (%s)", type(exc).__name__)
    _geo_reader = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("ucp-client")

# Keep the terminal readable: hide the libraries' own request-by-request logs.
for noisy in ("pyngrok", "httpx", "httpx2", "mcp"):
    logging.getLogger(noisy).setLevel(logging.WARNING)

PORT = 7000
PROFILE_PATH = Path(__file__).parent / "profile.json"

# The store used by the direct /api/mcp/... endpoints when no ?merchant= is given.
DEFAULT_MERCHANT = "pier1"

TOOL_CAPABILITIES = {
    "search_catalog": "dev.ucp.shopping.catalog.search",
    "lookup_catalog": "dev.ucp.shopping.catalog.lookup",
    "get_product": "dev.ucp.shopping.catalog.lookup",
    "create_cart": "dev.ucp.shopping.cart",
    "get_cart": "dev.ucp.shopping.cart",
    "update_cart": "dev.ucp.shopping.cart",
    "cancel_cart": "dev.ucp.shopping.cart",
    "create_checkout": "dev.ucp.shopping.checkout",
    "get_checkout": "dev.ucp.shopping.checkout",
    "update_checkout": "dev.ucp.shopping.checkout",
    "complete_checkout": "dev.ucp.shopping.checkout",
    "cancel_checkout": "dev.ucp.shopping.checkout",
}

# The UCP spec requires meta.idempotency-key for these tools.
IDEMPOTENT_TOOLS = {"cancel_cart", "complete_checkout", "cancel_checkout"}

# Stores now and then fail a call with a passing "Internal error"; the same call
# usually works a moment later, so it is tried once more before giving up.
RETRY_ERRORS = {"internal error"}
RETRY_DELAY = 1.0  # seconds

# Set on startup: our public URL (ngrok).
public_url: str | None = None

# The stores, from merchants.json; discovered on startup.
registry = Registry()

# Recent calls to the stores, newest first, served by /api/exchanges.
exchanges: list[dict] = []
MAX_EXCHANGES = 200


@asynccontextmanager
async def lifespan(app: FastAPI):
    global public_url

    # 1. Prepare the database before any request is served. Accounts come first:
    #    a buyer profile belongs to a user, so app_user must exist before it.
    auth.init_auth()
    init_db()
    logger.info("Buyer profile database ready")

    # 2. Start the tunnel, so the store can fetch our profile.
    try:
        ngrok_tunnel = ngrok.connect(addr=str(PORT))
    except PyngrokNgrokHTTPError as exc:
        # Free ngrok accounts allow one tunnel, so a second client.py can't start.
        raise RuntimeError(
            "Could not open the ngrok tunnel. Is client.py already running in another terminal?"
        ) from exc
    public_url = ngrok_tunnel.public_url
    logger.info(f"Public profile URL: {public_url}/profile.json")

    # 3. Read each store's /.well-known/ucp for its MCP endpoint, version and capabilities.
    await registry.discover_all(read_profile())
    available = [m.name for m in registry.all() if not m.error]
    logger.info(f"{len(available)} of {len(registry.all())} stores available: {', '.join(available)}")
    logger.info(f"Ready on http://localhost:{PORT} - start the frontend and open http://localhost:5173")

    yield
    ngrok.disconnect(ngrok_tunnel.public_url)


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_headers=["*"],
    allow_methods=["*"],
)


def read_profile() -> dict:
    with PROFILE_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def _forwarded_client_ip(request: Request) -> str | None:
    """Get the rightmost public IP from X-Forwarded-For."""
    forwarded_values = request.headers.getlist("x-forwarded-for")
    forwarded_for = ",".join(forwarded_values)
    if not forwarded_for:
        logger.info("Geolocation skipped: X-Forwarded-For header is missing")
        return None

    # Heroku appends the connecting client IP to the right side of this header.
    candidate = forwarded_for.rsplit(",", 1)[-1].strip()
    try:
        address = ipaddress.ip_address(candidate)
    except ValueError:
        logger.warning("Geolocation skipped: rightmost X-Forwarded-For value is not a valid IP")
        return None

    if not address.is_global:
        logger.info(
            "Geolocation skipped: forwarded address is not globally routable (IPv%s)",
            address.version,
        )
        return None

    logger.info("Geolocation accepted forwarded client IP (IPv%s)", address.version)
    return str(address)


def _browser_language(request: Request) -> str:
    accept_language = request.headers.get("accept-language", "")
    language = accept_language.split(",", 1)[0].split(";", 1)[0].strip()
    return language if language and language != "*" else "en"


# async def _lookup_location(client_ip: str, language: str) -> dict[str, str]:
#     location = {
#         "city": "",
#         "country": "",
#         "preferred_currency": "",
#         "language": language,
#         "region": "",
#         "postal_code": "",
#     }

#     api_key = os.getenv("IPGEOLOCATION_API_KEY")
#     if not api_key:
#         logger.warning("Geolocation unavailable: IPGEOLOCATION_API_KEY is not configured")
#         return location

#     logger.info("Geolocation provider request started (IPGeolocation.io)")
#     try:
#         async with httpx.AsyncClient(timeout=5.0) as client:
#             response = await client.get(
#                 "https://api.ipgeolocation.io/v3/ipgeo",
#                 params={"apiKey": api_key, "ip": client_ip},
#             )
#             logger.info("Geolocation provider responded with HTTP %s", response.status_code)
#             response.raise_for_status()
#             data = response.json()
#             print("This is the geolocation data\n ",data)
#     except httpx.HTTPStatusError as exc:
#         logger.warning("Geolocation provider returned HTTP %s", exc.response.status_code)
#         return location
#     except httpx.RequestError as exc:
#         logger.warning("Geolocation provider request failed (%s)", type(exc).__name__)
#         return location
#     except ValueError:
#         logger.warning("Geolocation provider returned invalid JSON")
#         return location

#     if not isinstance(data, dict) or data.get("message") or data.get("error"):
#         logger.warning("Geolocation provider returned an unavailable result")
#         return location

#     provider_location = data.get("location")
#     provider_currency = data.get("currency")
#     if not isinstance(provider_location, dict):
#         logger.warning("Geolocation provider response is missing location data")
#         return location

#     country = provider_location.get("country_code2")
#     if isinstance(country, str):
#         location["country"] = country.strip().upper()

#     city = provider_location.get("city")
#     if isinstance(city, str):
#         location["city"] = city.strip()

#     district = provider_location.get("district")
#     if location["city"]:
#         location["region"] = location["city"]
#     elif isinstance(district, str) and district.strip():
#         location["region"] = district.strip()

#     currency = provider_currency.get("code") if isinstance(provider_currency, dict) else None
#     if isinstance(currency, str):
#         location["preferred_currency"] = currency.strip().upper()

#     if not location["region"]:
#         region_code = provider_location.get("state_code")
#         if isinstance(region_code, str):
#             region_code = region_code.strip()
#             country_prefix = f"{location['country']}-"
#             location["region"] = (
#                 region_code[len(country_prefix):]
#                 if location["country"] and region_code.startswith(country_prefix)
#                 else region_code
#             )
#         elif isinstance(provider_location.get("state_prov"), str):
#             location["region"] = provider_location["state_prov"].strip()

#     postal_code = provider_location.get("zipcode")
#     if isinstance(postal_code, str):
#         location["postal_code"] = postal_code.strip()

#     logger.info(
#         "Geolocation lookup complete (city=%s, country=%s, currency=%s, region=%s, postal_code=%s)",
#         bool(location["city"]),
#         bool(location["country"]),
#         bool(location["preferred_currency"]),
#         bool(location["region"]),
#         bool(location["postal_code"]),
#     )
#     return location


# ----------------------------------------------------------- store calls

def _currency_for_country(country_code:str)-> str:
    if not country_code:
        return ""
    try:
        currencies=get_territory_currencies(country_code)
    except Exception:
        return ""
    return currencies[0].strip().upper() if currencies else ""

async def _lookup_location(client_ip:str, language:str)-> dict[str,str]:
    location={
        "city":"",
        "country":"",
        "preferred_currency":"",
        "language":language,
        "region":"",
        "postal_code":"",
    }

    if _geo_reader is None:
      logger.warning("Geolocation unavailable: GeoLite2 reader is not initialized")
      return location

    logger.info("Local GeoIP lookup started")
    try:
        record=_geo_reader.city(client_ip)
    except AddressNotFoundError:
        logger.info("Local GeoIP lookup: IP address not found in GeoLite2 database")
        return location
    except ValueError:
        logger.warning("Local GeoIP lookup skipped: invalid IP address format")
        return location
    except Exception as exc:
        logger.warning("Local GeoIP lookup failed (%s)", type(exc).__name__)
        return location

    city_names = record.city.names or {}
    subdivisions = [
        {"iso_code": subdivision.iso_code, "name": subdivision.name}
        for subdivision in record.subdivisions
    ]
    postal_code = record.postal.code

    logger.info(
        "GeoIP2 fields (city_names=%r, country_iso_code=%r, subdivisions=%r, postal_code=%r)",
        city_names,
        record.country.iso_code,
        subdivisions,
        postal_code,
    )

    country=record.country.iso_code
    if isinstance(country,str) and country.strip():
        location["country"]=country.strip().upper()
        location["preferred_currency"]=_currency_for_country(location["country"])

        city_en=city_names.get("en")
        if isinstance(city_en,str) and city_en.strip():
            city_val=city_en.strip()
            location["city"]=city_val
            location["region"]=city_val

        if isinstance(postal_code,str) and postal_code.strip():
            location["postal_code"]=postal_code.strip()

    logger.info(
        "Geolocation lookup complete (city=%r, country=%r, currency=%r, region=%r, postal_code=%r)",
        location["city"],
        location["country"],
        location["preferred_currency"],
        location["region"],
        location["postal_code"],
    )
    return location


def error_message(exc: BaseException) -> str:
    # The MCP client wraps errors in exception groups; show the real one.
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    return str(exc) or type(exc).__name__


def summarize(response: dict) -> str:
    """A one-line description of a store response, for the terminal."""
    parts = []
    if "products" in response:
        parts.append(f"{len(response['products'] or [])} products")
    if response.get("product"):
        parts.append(f"product '{response['product'].get('title')}'")
    if "line_items" in response:
        # Checkouts carry a status (incomplete, ready_for_complete, ...); carts don't.
        kind = f"checkout ({response['status']})" if response.get("status") else "cart"
        parts.append(f"{kind} {response.get('id')} with {len(response['line_items'] or [])} line items")
    if (response.get("pagination") or {}).get("has_next_page"):
        parts.append("more pages available")
    for message in response.get("messages") or []:
        parts.append(f"{message.get('type')}: {message.get('content')}")
    return ", ".join(parts) or "empty response"


def log_exchange(merchant: Merchant, tool: str, arguments: dict, started: float, status: int,
                 response=None, error=None):
    exchanges.insert(0, {
        "id": str(uuid.uuid4()),
        "merchant": merchant.id,
        "capability": TOOL_CAPABILITIES.get(tool, "discovery"),
        "method": tool,
        "url": merchant.endpoint,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "ok": error is None and (response or {}).get("ucp", {}).get("status") != "error",
        "duration_ms": round((time.perf_counter() - started) * 1000),
        "request_headers": {"UCP-Agent": f'profile="{public_url}/profile.json"'},
        "request_body": arguments,
        "response_body": response,
        "error": error,
    })
    del exchanges[MAX_EXCHANGES:]


async def call_mcp(merchant: Merchant, tool: str, arguments: dict) -> dict:
    """
    Call one of a store's UCP MCP tools and return its JSON result.
    `arguments` are the tool's own parameters; the `meta` block is added here,
    with an idempotency key for the tools whose spec requires one.
    """
    meta: dict = {"ucp-agent": {"profile": f"{public_url}/profile.json"}}
    if tool in IDEMPOTENT_TOOLS:
        meta["idempotency-key"] = str(uuid.uuid4())
    arguments = {"meta": meta, **arguments}

    for attempt in (1, 2):
        logger.info(f"  -> {merchant.id}.{tool} {json.dumps({k: v for k, v in arguments.items() if k != 'meta'})}")
        started = time.perf_counter()
        try:
            async with Client(merchant.endpoint) as mcp_client:
                result = await mcp_client.call_tool(tool, arguments)
            text = next((block.text for block in result.content if isinstance(block, TextContent)), "")
            # UCP returns its response in structuredContent; the text block is the same data as JSON.
            try:
                response = result.structured_content or json.loads(text)
            except json.JSONDecodeError:
                response = None
            # Business outcomes (e.g. cart not found) still come back as a UCP response,
            # even when the tool call is flagged as an error. Anything else is a real failure.
            if not isinstance(response, dict) or (result.is_error and "ucp" not in response):
                raise RuntimeError(text or "the store returned a tool error")
            break
        except Exception as exc:
            message = error_message(exc)
            logger.error(f"  <- {merchant.id}.{tool} failed: {message}")
            log_exchange(merchant, tool, arguments, started, 502, error=message)
            if attempt == 1 and message.strip().lower() in RETRY_ERRORS:
                await asyncio.sleep(RETRY_DELAY)
                continue
            raise HTTPException(status_code=502, detail=f"{merchant.name} {tool} failed: {message}")
    log_exchange(merchant, tool, arguments, started, 200, response)
    elapsed = round((time.perf_counter() - started) * 1000)
    outcome = "returned an error" if response.get("ucp", {}).get("status") == "error" else "OK"
    logger.info(f"  <- {merchant.id}.{tool} {outcome} in {elapsed} ms: {summarize(response)}")
    return response


def merchant_or_404(merchant_id: str) -> Merchant:
    merchant = registry.get(merchant_id)
    if not merchant:
        raise HTTPException(status_code=404, detail=f"Unknown merchant {merchant_id}")
    if merchant.error:
        raise HTTPException(status_code=503, detail=f"{merchant.name} is unavailable: {merchant.error}")
    return merchant


async def call_catalog(merchant_id: str, tool: str, catalog: dict) -> dict:
    """Catalog tools take their parameters under `catalog`."""
    return await call_mcp(merchant_or_404(merchant_id), tool, {"catalog": catalog})


async def call_store(merchant_id: str, tool: str, arguments: dict) -> dict:
    return await call_mcp(merchant_or_404(merchant_id), tool, arguments)


def check_ucp_status(response: dict, action: str) -> dict:
    """
    UCP reports business outcomes (e.g. cart not found) as a normal result with
    ucp.status "error" and the reason in `messages`. Turn those into HTTP errors.
    """
    if response.get("ucp", {}).get("status") != "error":
        return response
    msgs = response.get("messages") or []
    detail = "; ".join(m.get("content", "") for m in msgs) or f"{action} failed"
    status = 404 if any(str(m.get("code", "")).endswith("not_found") for m in msgs) else 422
    raise HTTPException(status_code=status, detail=detail)


shop = Shop(registry, call_mcp)
agent = Agent(shop)


# ------------------------------------------------------------ endpoints


@app.get("/profile.json")
async def get_agent_profile(request: Request):
    """
    Return this agent's UCP profile. UCP requires Cache-Control with `public` and a
    max-age of at least 60 seconds, and recommends a validator such as ETag.
    """
    logger.info(f"Profile fetched by: {request.client.host} ({request.headers.get('user-agent')})")
    profile = read_profile()
    etag = '"' + hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()[:32] + '"'
    headers = {"Cache-Control": "public, max-age=3600", "ETag": etag}
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return JSONResponse(profile, headers=headers)


# ------------------------------------------------------------ login


class LoginRequest(BaseModel):
    username: str
    password: str


def current_user(authorization: str = Header(default="")) -> str:
    """The logged-in user for this request, from `Authorization: Bearer <token>`.

    Endpoints that touch a buyer profile depend on this, so the username they act
    on always comes from a verified token and never from the request body.
    """
    token = authorization.removeprefix("Bearer ").strip()
    username = auth.username_for(token) if token else None
    if not username:
        raise HTTPException(status_code=401, detail="Log in to continue")
    return username


@app.get("/api/auto-detect-location", dependencies=[Depends(current_user)])
async def auto_detect_location(
    request: Request,
) -> dict[str, str]:
    """Geolocate the rightmost public IP in the forwarded-for header."""
    logger.info("Location detection request received")
    location = {
        "city": "",
        "country": "",
        "preferred_currency": "",
        "language": _browser_language(request),
        "region": "",
        "postal_code": "",
    }

    client_ip = _forwarded_client_ip(request)
    if not client_ip:
        return location

    return await _lookup_location(client_ip, location["language"])


@app.post("/api/login")
async def log_in(body: LoginRequest):
    """Exchange an account's username and password for a token."""
    token = auth.login(body.username, body.password)
    if not token:
        # The same message either way: it must not reveal which accounts exist.
        logger.info(f"Login failed for {body.username!r}")
        raise HTTPException(status_code=401, detail="Wrong username or password")
    logger.info(f"Logged in: {body.username}")
    return {"token": token, "username": body.username}


@app.post("/api/logout")
async def log_out(authorization: str = Header(default=""), username: str = Depends(current_user)):
    """Invalidate this token. The user's saved profile is untouched."""
    auth.logout(authorization.removeprefix("Bearer ").strip())
    logger.info(f"Logged out: {username}")
    return {"status": "logged out"}


@app.get("/api/me")
async def who_am_i(username: str = Depends(current_user)):
    """Who the token belongs to. Lets the frontend check a stored token on page load."""
    return {"username": username}


# ------------------------------------------------------------ buyer profile


class BuyerUpdate(BaseModel):
    model_config = {"extra": "forbid"}
    first_name: str | None = None
    last_name: str | None = None
    email: str | None = None
    phone: str | None = None


class MarketUpdate(BaseModel):
    model_config = {"extra": "forbid"}
    country: str | None = None
    preferred_currency: str | None = None
    language: str | None = None
    region: str | None = None
    postal_code: str | None = None


class ProfilePatch(BaseModel):
    model_config = {"extra": "forbid"}
    buyer: BuyerUpdate | None = None
    market: MarketUpdate | None = None


@app.get("/api/profile")
async def read_buyer_profile(username: str = Depends(current_user)):
    """Return this user's buyer profile (buyer info + market preferences)."""
    return get_profile(username)


@app.patch("/api/profile")
async def patch_buyer_profile(body: ProfilePatch, username: str = Depends(current_user)):
    """Partially update this user's buyer profile.

    Only explicitly provided fields are changed. An explicit null clears a field.
    Fields absent from the request body are preserved unchanged.
    """
    buyer = body.buyer.model_dump(exclude_unset=True) if body.buyer else {}
    market = body.market.model_dump(exclude_unset=True) if body.market else {}
    try:
        return update_profile(username, buyer, market)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


# ------------------------------------------------------------ chat


def _extract_signals(request: Request) -> dict:
    """Build a UCP signals dict from the HTTP request.

    Uses the direct client address (request.client.host) rather than X-Forwarded-For
    to avoid blindly trusting proxy headers without a configured trust relationship.
    These signals are forwarded to the store in UCP requests; they are not stored in
    the buyer profile database.

    Supported by the official UCP SignalsCreateRequest schema:
      - dev.ucp.buyer_ip
      - dev.ucp.user_agent
    """
    signals: dict = {}
    if request.client and request.client.host:
        signals["dev.ucp.buyer_ip"] = request.client.host
    user_agent = request.headers.get("user-agent")
    if user_agent:
        signals["dev.ucp.user_agent"] = user_agent
    return signals


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


@app.post("/api/chat")
async def chat_turn(body: ChatRequest, request: Request, username: str = Depends(current_user)):
    """One chat turn: the reply is a list of blocks the frontend renders."""
    logger.info(f"Chat [{username}]: {body.message!r}")
    signals = _extract_signals(request)
    reply = await agent.reply(body.message, body.session_id, username, signals)
    logger.info(f"Reply: {', '.join(block['type'] for block in reply['blocks'])}")
    return reply


class CheckoutDetails(BaseModel):
    email: str | None = None
    first_name: str | None = None
    last_name: str | None = None
    phone: str | None = None
    street_address: str | None = None
    city: str | None = None
    region: str | None = None
    postal_code: str | None = None
    country: str | None = None


class CheckoutDetailsRequest(BaseModel):
    session_id: str
    details: CheckoutDetails


@app.post("/api/checkout/details")
async def checkout_details(body: CheckoutDetailsRequest, request: Request,
                           username: str = Depends(current_user)):
    """The checkout card's delivery details form: saved on the checkout in one update."""
    logger.info(f"Chat [{username}]: delivery details form submitted")
    details = {k: (v.strip() or None) if isinstance(v, str) else v for k, v in body.details.model_dump().items()}
    signals = _extract_signals(request)
    return await agent.submit_details(body.session_id, details, username, signals)


class StartCheckoutRequest(BaseModel):
    session_id: str
    store: str


@app.post("/api/checkout/start")
async def start_checkout(body: StartCheckoutRequest, request: Request,
                         username: str = Depends(current_user)):
    """A cart card's Checkout button: opens the checkout for that card's store."""
    if not registry.get(body.store):
        raise HTTPException(status_code=404, detail=f"Unknown store {body.store}")
    logger.info(f"Chat [{username}]: checkout button pressed for {body.store}")
    reply = await agent.start_checkout(body.session_id, body.store, username, _extract_signals(request))
    logger.info(f"Reply: {', '.join(block['type'] for block in reply['blocks'])}")
    return reply


async def probe(merchant: Merchant) -> tuple[int, int]:
    """A store's /.well-known/ucp status code and latency in ms (status 0 if unreachable)."""
    started = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as client:
            status = (await client.get(f"{merchant.url}/.well-known/ucp")).status_code
    except httpx.HTTPError:
        status = 0
    return status, round((time.perf_counter() - started) * 1000)


@app.get("/api/health")
async def health():
    """Status of this client and of the stores it talks to (the sidebar shows one summary)."""
    merchants = registry.all()
    probes = await asyncio.gather(*(probe(m) for m in merchants))
    online = [m for m, (status, _) in zip(merchants, probes) if status == 200 and not m.error]
    return {
        "agent": {
            "status": "ok",
            "version": read_profile()["ucp"]["version"],
            "profile_url": f"{public_url}/profile.json",
            "merchant_url": ", ".join(m.url for m in merchants),
        },
        "merchant": {
            "reachable": bool(online),
            "status": 200 if online else 0,
            "latency_ms": max(latency for _, latency in probes),
            "name": f"{len(online)} of {len(merchants)} stores online",
        },
        # One row per store for the sidebar; the first listed category is the main one.
        "stores": [
            {
                "id": m.id,
                "name": m.name,
                "url": m.url,
                "logo": m.logo,
                "category": m.categories[0] if m.categories else None,
                "online": status == 200 and not m.error,
            }
            for m, (status, _) in zip(merchants, probes)
        ],
    }


@app.get("/api/merchants")
async def list_merchants():
    return [m.summary() for m in registry.all()]


@app.get("/api/exchanges")
async def list_exchanges(limit: int = 40):
    return {"exchanges": exchanges[:max(1, min(limit, MAX_EXCHANGES))], "total": len(exchanges)}


@app.delete("/api/exchanges")
async def clear_exchanges():
    exchanges.clear()
    return Response(status_code=204)


# ------------------------------------------- direct catalog, cart, checkout


class GetCartRequest(BaseModel):
    id: str


class MCPUpdateCartRequest(BaseModel):
    id: str
    cart: CartUpdateRequest


class CancelCartRequest(BaseModel):
    id: str


class CheckoutCreateMCPRequest(CheckoutCreateRequest):
    # UCP lets a checkout start from an existing cart (cart_id) instead of line items.
    line_items: list[LineItemCreateRequest] | None = None
    cart_id: str | None = None


class GetCheckoutRequest(BaseModel):
    id: str


class MCPUpdateCheckoutRequest(BaseModel):
    id: str
    checkout: CheckoutUpdateRequest


# Used by the complete (payment) endpoint, which is switched off for now.
# class MCPCompleteCheckoutRequest(BaseModel):
#     id: str
#     checkout: CheckoutCompleteRequest


class CancelCheckoutRequest(BaseModel):
    id: str


@app.post("/api/mcp/catalog/search/")
async def search_products_mcp(query: SearchRequest, merchant: str = DEFAULT_MERCHANT):
    """Search products via an MCP client."""
    response = await call_catalog(merchant, "search_catalog", {"query": query.query})
    return response.get("products")


@app.post("/api/mcp/catalog/lookup")
async def lookup_products_mcp(request: LookupRequest, merchant: str = DEFAULT_MERCHANT):
    """
    Lookup one or more products via an MCP client.
    Requires a list of one or more valid product IDs.
    The response from the MCP server can be one of three possible options:
        1. Success: A list of one or more products.
        2. Partial success: Not all specified products were found. Messages data indicates which products could not be found and why.
        3. Error: Not a single product specified by the product IDs could be found.
    """
    response = await call_catalog(merchant, "lookup_catalog", {"ids": sorted(set(request.ids))})
    products = response.get("products") or []
    messages = response.get("messages") or []
    if not products:
        logger.info("No products found. Ensure entered IDs are valid.")
        return messages
    if not messages:
        return products
    logger.info("Product search returned partial results. Some IDs are invalid.")
    for message in messages:
        logger.info(f"Type: {message.get('type')}, Code: {message.get('code')}, Content: {message.get('content')}")
    return {"products": products, "messages": messages}


@app.post("/api/mcp/catalog/product")
async def get_product_detail(request: GetProductRequest, merchant: str = DEFAULT_MERCHANT):
    response = await call_catalog(merchant, "get_product", {"id": request.id})
    if response.get("product"):
        return response["product"]
    logger.info("No products found. Ensure entered IDs are valid.")
    return response.get("messages") or []


@app.post("/api/mcp/cart/create")
async def create_cart_mcp(request: CartCreateRequest, merchant: str = DEFAULT_MERCHANT):
    """
    Create a new cart via an MCP client.
    Expects a list of Variant IDs and quantities.
    """
    cart = request.model_dump(mode="json", exclude_none=True)
    return check_ucp_status(await call_store(merchant, "create_cart", {"cart": cart}), "Cart creation")


@app.post("/api/mcp/cart/get")
async def get_cart_mcp(request: GetCartRequest, merchant: str = DEFAULT_MERCHANT):
    """
    Fetch an existing cart via an MCP client.
    Expects a valid Cart ID.
    """
    return check_ucp_status(await call_store(merchant, "get_cart", {"id": request.id}), "Cart fetch")


@app.post("/api/mcp/cart/update")
async def update_cart_mcp(request: MCPUpdateCartRequest, merchant: str = DEFAULT_MERCHANT):
    """
    Update an existing cart via an MCP client.
    UCP: the platform must send the entire cart; line_items fully replaces the cart's contents.
    """
    cart = request.cart.model_dump(mode="json", exclude_none=True)
    return check_ucp_status(await call_store(merchant, "update_cart", {"id": request.id, "cart": cart}), "Cart update")


@app.post("/api/mcp/cart/cancel")
async def cancel_cart_mcp(request: CancelCartRequest, merchant: str = DEFAULT_MERCHANT):
    """Cancel an existing cart via an MCP client."""
    response = check_ucp_status(await call_store(merchant, "cancel_cart", {"id": request.id}), "Cart cancellation")
    logger.info(f"Cart cancelled: {request.id}")
    return response


@app.post("/api/mcp/checkout/create")
async def create_checkout_mcp(request: CheckoutCreateMCPRequest, merchant: str = DEFAULT_MERCHANT):
    """
    Create a checkout via an MCP client.
    Accepts either a cart_id (cart-to-checkout conversion) or line_items directly.
    """
    checkout = request.model_dump(mode="json", exclude_none=True)
    if not checkout.get("cart_id") and not checkout.get("line_items"):
        raise HTTPException(status_code=400, detail="Provide either cart_id or line_items")
    if checkout.get("cart_id"):
        # The store takes the items from the cart; line_items is still a required field.
        checkout.setdefault("line_items", [])
    return check_ucp_status(await call_store(merchant, "create_checkout", {"checkout": checkout}), "Checkout creation")


@app.post("/api/mcp/checkout/get")
async def get_checkout_mcp(request: GetCheckoutRequest, merchant: str = DEFAULT_MERCHANT):
    """
    Fetch an existing checkout via an MCP client.
    Expects a valid Checkout ID.
    """
    return check_ucp_status(await call_store(merchant, "get_checkout", {"id": request.id}), "Checkout fetch")


@app.post("/api/mcp/checkout/update")
async def update_checkout_mcp(request: MCPUpdateCheckoutRequest, merchant: str = DEFAULT_MERCHANT):
    """
    Update an existing checkout via an MCP client.
    Note: The checkout payload is a full replacement of the session state.
    """
    checkout = request.checkout.model_dump(mode="json", exclude_none=True)
    return check_ucp_status(
        await call_store(merchant, "update_checkout", {"id": request.id, "checkout": checkout}), "Checkout update"
    )


# Payment is switched off for now; uncomment to bring back placing the order
# (also uncomment MCPCompleteCheckoutRequest and the CheckoutCompleteRequest import).
# @app.post("/api/mcp/checkout/complete")
# async def complete_checkout_mcp(request: MCPCompleteCheckoutRequest, merchant: str = DEFAULT_MERCHANT):
#     ...


@app.post("/api/mcp/checkout/cancel")
async def cancel_checkout_mcp(request: CancelCheckoutRequest, merchant: str = DEFAULT_MERCHANT):
    """Cancel an existing checkout via an MCP client."""
    response = check_ucp_status(await call_store(merchant, "cancel_checkout", {"id": request.id}), "Checkout cancellation")
    logger.info(f"Checkout cancelled: {request.id}")
    return response


if __name__ == "__main__":
    import uvicorn

    # localhost only: ngrok and the frontend dev server both reach it locally.
    uvicorn.run("client:app", host="127.0.0.1", port=PORT)
