"""
Report generation module.

Provides ReportGenerator with:
    generate(data, format="json")      -> dict
    generate(data, format="html")      -> str (HTML)
    generate(data, format="markdown")  -> str

Designed to consume the dict returned by DataStore.get_session(...).
Missing keys are tolerated and defaulted, so partial sessions still produce a report.
"""
from datetime import datetime
from typing import Any, Dict, Optional
import html as _html
from loguru import logger


class ReportGenerator:
    """Generates session reports in JSON, HTML, or Markdown."""

    def __init__(self, title: str = "Driver Drowsiness Session Report"):
        self.title = title
        logger.info("ReportGenerator initialized")

    # ---------------- Public API ----------------

    def generate(self, data: Optional[Dict[str, Any]], format: str = "json") -> Any:
        """
        Generate a report from a session data dict.

        Args:
            data: dict from DataStore.get_session(...). May be None or partial.
            format: "json" | "html" | "markdown" (aliases: "md")

        Returns:
            dict for json, str for html/markdown.
        """
        data = data or {}
        normalized = self._normalize(data)
        fmt = (format or "json").lower().strip()

        if fmt == "json":
            return normalized
        if fmt in ("html", "htm"):
            return self._to_html(normalized)
        if fmt in ("markdown", "md"):
            return self._to_markdown(normalized)

        raise ValueError(
            f"Unsupported report format: {format!r} "
            f"(expected 'json', 'html', or 'markdown')"
        )

    # ---------------- Normalization ----------------

    def _normalize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Coerce any session dict into a stable report structure."""
        event_counts = data.get("event_counts") or {}
        if not isinstance(event_counts, dict):
            event_counts = {}

        return {
            "title": self.title,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "session_id": str(data.get("session_id", data.get("id", "unknown"))),
            "duration_seconds": float(
                data.get("duration", data.get("duration_seconds", 0.0)) or 0.0
            ),
            "total_frames": int(
                data.get("total_frames", data.get("frame_count", 0)) or 0
            ),
            "event_counts": {str(k): int(v) for k, v in event_counts.items()},
            "avg_risk_score": float(
                data.get("avg_risk", data.get("average_score", 0.0)) or 0.0
            ),
            "max_risk_score": float(
                data.get("max_risk", data.get("max_score", 0.0)) or 0.0
            ),
            "max_risk_level": str(
                data.get("max_risk_level", data.get("overall_level", "LOW"))
            ),
            "alert_count": int(data.get("alert_count", data.get("alerts", 0)) or 0),
            "timeline": data.get("timeline", data.get("events", [])) or [],
        }

    # ---------------- Renderers ----------------

    def _to_html(self, r: Dict[str, Any]) -> str:
        def esc(x):
            return _html.escape(str(x))

        rows = "".join(
            f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>"
            for k, v in r["event_counts"].items()
        ) or "<tr><td colspan='2'><em>No events recorded</em></td></tr>"

        level = esc(r["max_risk_level"])
        level_color = {
            "LOW": "#2e7d32",
            "MEDIUM": "#f9a825",
            "HIGH": "#c62828",
        }.get(level, "#555")

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{esc(r['title'])}</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
          max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #222; }}
  h1 {{ font-size: 1.5rem; margin-bottom: 0.25rem; }}
  .meta {{ color: #666; font-size: 0.9rem; margin-bottom: 1.5rem; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
  th, td {{ border: 1px solid #ddd; padding: 0.5rem 0.75rem; text-align: left; }}
  th {{ background: #f5f5f5; }}
  .kpi {{ display: inline-block; margin-right: 1.5rem; }}
  .kpi strong {{ display: block; font-size: 1.25rem; }}
  .level {{ font-weight: 700; color: {level_color}; }}
</style>
</head>
<body>
  <h1>{esc(r['title'])}</h1>
  <div class="meta">
    Session <strong>{esc(r['session_id'])}</strong> &middot;
    Generated {esc(r['generated_at'])}
  </div>

  <div>
    <div class="kpi"><strong>{r['total_frames']}</strong>Frames</div>
    <div class="kpi"><strong>{r['duration_seconds']:.1f}s</strong>Duration</div>
    <div class="kpi"><strong>{r['avg_risk_score']:.2f}</strong>Avg Risk</div>
    <div class="kpi"><strong>{r['max_risk_score']:.2f}</strong>Max Risk</div>
    <div class="kpi"><strong>{r['alert_count']}</strong>Alerts</div>
    <div class="kpi"><strong class="level">{level}</strong>Max Level</div>
  </div>

  <h2>Event Counts</h2>
  <table>
    <thead><tr><th>Event</th><th>Count</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</body>
</html>"""

    def _to_markdown(self, r: Dict[str, Any]) -> str:
        lines = [
            f"# {r['title']}",
            "",
            f"- **Session:** {r['session_id']}",
            f"- **Generated:** {r['generated_at']}",
            f"- **Frames:** {r['total_frames']}",
            f"- **Duration:** {r['duration_seconds']:.1f}s",
            f"- **Avg risk:** {r['avg_risk_score']:.2f}",
            f"- **Max risk:** {r['max_risk_score']:.2f}",
            f"- **Alerts:** {r['alert_count']}",
            f"- **Max level:** {r['max_risk_level']}",
            "",
            "## Event counts",
            "",
        ]
        if r["event_counts"]:
            lines += ["| Event | Count |", "|---|---|"]
            lines += [f"| {k} | {v} |" for k, v in r["event_counts"].items()]
        else:
            lines.append("_No events recorded._")
        return "\n".join(lines)