"""Read-only Acuity Scheduling tools for the voice agent.

The bot can look up locations, exams, prices and open times. It cannot book, change or
cancel anything: every request goes through AcuityClient._request, which refuses
any call that is not in ALLOWED_CALLS. Do not add /appointments there.
"""

import os
import re
from datetime import date, datetime
from zoneinfo import ZoneInfo

import httpx
from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services.llm_service import FunctionCallParams

BASE_URL = "https://acuityscheduling.com/api/v1"

# check-times is a POST, but it only validates a time; it does not reserve it.
ALLOWED_CALLS = frozenset(
    {
        ("GET", "/appointment-types"),
        ("GET", "/calendars"),
        ("GET", "/availability/dates"),
        ("GET", "/availability/times"),
        ("GET", "/availability/classes"),
        ("POST", "/availability/check-times"),
    }
)

MAX_RESULTS = 40


class AcuityError(Exception):
    """A problem described in words the model can act on."""


def clinic_timezone() -> ZoneInfo | None:
    """ACUITY_TIMEZONE, or None to use Acuity's business timezone."""
    name = (os.getenv("ACUITY_TIMEZONE") or "").strip()
    return ZoneInfo(name) if name else None


def clinic_today() -> date:
    """Today at the clinic (this computer's date if ACUITY_TIMEZONE is not set)."""
    return datetime.now(clinic_timezone()).date()


def _spoken_date(d: date) -> str:
    return f"{d:%A, %B} {d.day}, {d.year}"


def _spoken_time(dt: datetime) -> str:
    return f"{dt.hour % 12 or 12}:{dt:%M %p}"


class AcuityClient:
    def __init__(self, transport: httpx.AsyncBaseTransport | None = None):
        self._user_id = (os.getenv("ACUITY_USER_ID") or "").strip()
        self._api_key = (os.getenv("ACUITY_API_KEY") or "").strip()
        timezone = clinic_timezone()
        self._tz_params = {"timezone": timezone.key} if timezone else {}
        self._types: dict[int, dict] | None = None
        self._calendars: dict[int, dict] | None = None
        self._http = httpx.AsyncClient(
            auth=httpx.BasicAuth(self._user_id, self._api_key),
            timeout=10,
            follow_redirects=False,
            transport=transport,
        )
        if not (self._user_id and self._api_key):
            logger.warning("ACUITY_USER_ID / ACUITY_API_KEY not set: no live exams or times")

    async def close(self):
        await self._http.aclose()

    async def _request(self, method: str, path: str, **kwargs):
        if (method, path) not in ALLOWED_CALLS:
            raise PermissionError(f"Blocked Acuity call: {method} {path}")
        if not (self._user_id and self._api_key):
            raise AcuityError("The scheduling system is not connected.")
        try:
            response = await self._http.request(method, BASE_URL + path, **kwargs)
            if response.status_code != 200:
                logger.error(f"Acuity {method} {path} returned HTTP {response.status_code}")
                raise AcuityError("The scheduling system could not answer that request.")
            return response.json()
        except (httpx.HTTPError, ValueError) as e:
            logger.error(f"Acuity {method} {path} failed: {type(e).__name__}")
            raise AcuityError("The scheduling system could not be reached.") from e

    async def appointment_types(self) -> dict[int, dict]:
        """Active, public appointment types by ID, loaded once per call."""
        if self._types is None:
            data = await self._request("GET", "/appointment-types")
            self._types = {
                int(t["id"]): t
                for t in data
                if str(t.get("active", True)).lower() != "false" and not t.get("private")
            }
        return self._types

    async def _type_id(self, args) -> int:
        try:
            type_id = int(args["exam_id"])
        except (KeyError, TypeError, ValueError):
            type_id = None
        if type_id not in await self.appointment_types():
            raise AcuityError("Unknown exam_id. Call get_exams first and use an id it returns.")
        return type_id

    async def calendars(self) -> dict[int, dict]:
        """Acuity calendars by ID, loaded once per call. Each one is a clinic location."""
        if self._calendars is None:
            data = await self._request("GET", "/calendars")
            self._calendars = {int(c["id"]): c for c in data}
        return self._calendars

    async def _location(self, args, type_id: int) -> tuple[int, str]:
        """The chosen location's calendar ID and name, checked against the exam."""
        calendars = await self.calendars()
        try:
            location_id = int(args["location_id"])
        except (KeyError, TypeError, ValueError):
            location_id = None
        if location_id not in calendars:
            raise AcuityError(
                "Unknown location_id. Call get_locations and ask the caller which one they want."
            )
        name = str(calendars[location_id].get("name") or "").strip()
        offered = (await self.appointment_types())[type_id].get("calendarIDs") or []
        if location_id not in offered:
            raise AcuityError(f"That exam is not offered at {name}.")
        return location_id, name

    def _month(self, args) -> str:
        current = f"{clinic_today():%Y-%m}"
        month = str(args.get("month") or current)
        if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
            raise AcuityError("month must look like 2027-01.")
        if month < current:
            raise AcuityError(f"That month is in the past. The current month is {current}.")
        return month

    # --- Tools -----------------------------------------------------------

    async def get_locations(self, args) -> dict:
        # Only these fields: calendars also carry staff email addresses.
        return {
            "locations": [
                {
                    "location_id": c["id"],
                    "name": str(c.get("name") or "").strip(),
                    "address": str(c.get("location") or "").strip() or "not listed",
                }
                for c in (await self.calendars()).values()
            ]
        }

    async def get_exams(self, args) -> dict:
        types = list((await self.appointment_types()).values())
        words = re.findall(r"\w+", str(args.get("search") or "").lower())
        if words:
            # Best matches first; with no match at all, show the whole list.
            def score(t):
                text = f"{t.get('name')} {t.get('category')} {t.get('description')}".lower()
                return sum(w in text for w in words)

            best = max(map(score, types), default=0)
            if best:
                types = [t for t in types if score(t) == best]
        exams = []
        for t in types[:MAX_RESULTS]:
            try:
                price = float(t.get("price") or 0)
            except ValueError:
                price = 0
            exams.append(
                {
                    "exam_id": t["id"],
                    "name": t.get("name"),
                    "category": t.get("category"),
                    "price": f"{price:.2f}" if price else "not listed",
                    "minutes": t.get("duration"),
                    "kind": t.get("type"),
                }
            )
        return {"exams": exams, "more_not_shown": max(0, len(types) - MAX_RESULTS)}

    async def get_available_dates(self, args) -> dict:
        type_id, month = await self._type_id(args), self._month(args)
        location_id, location = await self._location(args, type_id)
        data = await self._request(
            "GET",
            "/availability/dates",
            params={
                "month": month,
                "appointmentTypeID": type_id,
                "calendarID": location_id,
                **self._tz_params,
            },
        )
        days = sorted(date.fromisoformat(d["date"]) for d in data)
        days = [d for d in days if d >= clinic_today()]
        return {
            "location": location,
            "month": month,
            "dates": [{"date": d.isoformat(), "say": _spoken_date(d)} for d in days],
        }

    async def get_available_times(self, args) -> dict:
        type_id = await self._type_id(args)
        try:
            day = date.fromisoformat(str(args.get("date")))
        except ValueError:
            raise AcuityError("date must look like 2027-01-15.") from None
        if day < clinic_today():
            raise AcuityError("That date is in the past.")
        location_id, location = await self._location(args, type_id)
        data = await self._request(
            "GET",
            "/availability/times",
            params={
                "date": day.isoformat(),
                "appointmentTypeID": type_id,
                "calendarID": location_id,
                **self._tz_params,
            },
        )
        slots = sorted({t["time"] for t in data})
        return {
            "location": location,
            "date": _spoken_date(day),
            "times": [
                {"say": _spoken_time(datetime.fromisoformat(s)), "datetime": s} for s in slots
            ],
        }

    async def get_available_classes(self, args) -> dict:
        params = {"month": self._month(args), **self._tz_params}
        if args.get("exam_id"):
            params["appointmentTypeID"] = await self._type_id(args)
        data = await self._request("GET", "/availability/classes", params=params)
        classes = []
        for c in data[:MAX_RESULTS]:
            start = datetime.fromisoformat(c["time"])
            classes.append(
                {
                    "name": c.get("name"),
                    "say": f"{_spoken_date(start.date())} at {_spoken_time(start)}",
                    "spots_left": c.get("slotsAvailable"),
                }
            )
        return {"classes": classes}

    async def check_time(self, args) -> dict:
        type_id = await self._type_id(args)
        try:
            when = datetime.fromisoformat(str(args.get("datetime")))
        except ValueError:
            when = None
        if when is None or when.tzinfo is None:
            raise AcuityError("Use a datetime value exactly as get_available_times returned it.")
        location_id, location = await self._location(args, type_id)
        data = await self._request(
            "POST",
            "/availability/check-times",
            json={
                "datetime": str(args["datetime"]),
                "appointmentTypeID": type_id,
                "calendarID": location_id,
            },
        )
        result = data[0] if isinstance(data, list) and data else data
        is_open = isinstance(result, dict) and result.get("valid") is True
        return {
            "location": location,
            "time": f"{_spoken_date(when.date())} at {_spoken_time(when)}",
            "still_open": is_open,
            "note": "Nothing was booked or held.",
        }


def acuity_tools(client: AcuityClient) -> list[FunctionSchema]:
    """The tools offered to the model. None of them can book."""

    def tool(method, description, properties, required):
        async def handler(params: FunctionCallParams):
            try:
                result = await method(params.arguments)
            except AcuityError as e:
                result = {"error": str(e)}
            except Exception as e:
                logger.error(f"{method.__name__} failed: {type(e).__name__}: {e}")
                result = {"error": "The lookup failed."}
            await params.result_callback(result)

        return FunctionSchema(
            name=method.__name__,
            description=description,
            properties=properties,
            required=required,
            handler=handler,
        )

    exam_id = {"type": "integer", "description": "exam_id returned by get_exams"}
    location_id = {"type": "integer", "description": "location_id returned by get_locations"}
    month = {"type": "string", "description": "Month as YYYY-MM. Defaults to the current month"}
    return [
        tool(
            client.get_locations,
            "List the clinic's locations with street address and location_id.",
            {},
            [],
        ),
        tool(
            client.get_exams,
            "Look up the clinic's exams with current price, length and exam_id.",
            {"search": {"type": "string", "description": "Words from the exam name, e.g. thyroid"}},
            [],
        ),
        tool(
            client.get_available_dates,
            "List the dates in a month that have openings for an exam at one location.",
            {"exam_id": exam_id, "location_id": location_id, "month": month},
            ["exam_id", "location_id"],
        ),
        tool(
            client.get_available_times,
            "List the open times for an exam at one location on one date.",
            {
                "exam_id": exam_id,
                "location_id": location_id,
                "date": {"type": "string", "description": "Date as YYYY-MM-DD"},
            },
            ["exam_id", "location_id", "date"],
        ),
        tool(
            client.get_available_classes,
            "List open group classes in a month. Only for items whose kind is class.",
            {"exam_id": exam_id, "month": month},
            [],
        ),
        tool(
            client.check_time,
            "Check that one specific time is still open. Does not book or hold it.",
            {
                "exam_id": exam_id,
                "location_id": location_id,
                "datetime": {
                    "type": "string",
                    "description": "datetime exactly as returned by get_available_times",
                },
            },
            ["exam_id", "location_id", "datetime"],
        ),
    ]
