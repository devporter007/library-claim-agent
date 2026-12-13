"""Human-readable report rendered from claim_packet.json (nothing computed here)."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, select_autoescape

TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Contents claim packet {{ p.sweep.id }}</title>
<style>
body{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#1b1b1b;max-width:1200px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:28px 0 8px;border-bottom:1px solid #ddd;padding-bottom:4px}
table{border-collapse:collapse;width:100%;font-size:12.5px} th,td{border-bottom:1px solid #eee;padding:5px 6px;text-align:left;vertical-align:top}
th{background:#f6f6f6;position:sticky;top:0} .num{text-align:right;white-space:nowrap}
.chip{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px}
.identified,.priced{background:#e3f4e6}.unidentified,.unpriced{background:#f1f1f1}.needs_appraisal{background:#fde8d4}.range{background:#e6eefb}
img.crop{max-height:70px;max-width:70px;object-fit:contain;background:#fafafa}
.muted{color:#777;font-size:12px} .grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.card{border:1px solid #e3e3e3;border-radius:8px;padding:10px} .card b{font-size:18px;display:block}
a{color:#2456a6}
</style></head><body>
<h1>Contents claim packet: home library</h1>
<div class="muted">Sweep {{ p.sweep.id }} · captured {{ p.sweep.captured_at }} · {{ p.sweep.duration_s }} s · {{ p.sweep.country }} / {{ p.sweep.currency }} · device: {{ p.sweep.device or "n/a" }}
{% if p.sweep.video %} · <a href="{{ p.sweep.video }}">sweep video</a>{% endif %}</div>

<h2>Summary</h2>
<div class="grid">
<div class="card"><b>{{ t.book_count }}</b>books ({{ t.books_identified }} identified, {{ t.books_unidentified }} unidentified)</div>
<div class="card"><b>{{ money(t.books_replacement_cost) }}</b>books, replacement cost ({{ t.books_with_replacement_price }} priced)</div>
<div class="card"><b>{{ money(t.books_used_value) }}</b>books, used market value ({{ t.books_with_used_price }} priced)</div>
<div class="card"><b>{{ money(t.items_replacement_cost_low) }} – {{ money(t.items_replacement_cost_high) }}</b>{{ t.items_count }} other items, replacement</div>
<div class="card"><b>{{ t.shelf_run_m }} m</b>shelf run</div>
<div class="card"><b>{{ t.excluded_from_totals }}</b>lines excluded from totals (no price or held for appraisal)</div>
<div class="card"><b>{{ t.books_needs_appraisal + t.items_needs_appraisal }}</b>lines held for human appraisal</div>
<div class="card"><b>{{ p.review_queue|length }}</b>review-queue entries</div>
</div>
<p class="muted">Totals are summed in code from the lines below. Lines without a price are excluded, not estimated.
Appraisal threshold: {{ t.appraisal_threshold_local or "n/a" }} {{ t.currency }}. {{ t.shelf_run_note }}.</p>

<h2>Room</h2>
{% set r = p.room %}
{% if r.floor_area_m2 %}
<table><tr><th>Length</th><th>Width</th><th>Ceiling</th><th>Floor area</th><th>Wall area (gross)</th><th>Wall area net of openings</th><th>Shelved wall area</th><th>Confidence</th></tr>
<tr><td>{{ r.length_m }} m</td><td>{{ r.width_m }} m</td><td>{{ r.height_m }} m</td>
<td>{{ r.floor_area_m2 }} m² ({{ r.floor_area_ft2 }} ft²)</td><td>{{ r.wall_area_m2 }} m² ({{ r.wall_area_ft2 }} ft²)</td>
<td>{{ r.wall_area_net_of_openings_m2 }} m²</td><td>{{ r.shelved_wall_area_m2 }} m² ({{ r.shelved_wall_area_ft2 }} ft²)</td><td>{{ r.confidence }}</td></tr></table>
{% else %}<p>Room not measured.</p>{% endif %}
<p class="muted">Shape: {{ r.shape }}. Method: {{ r.scale_method }}. {{ r.notes|join("; ") }}</p>
<table><tr><th>Wall</th><th>Width</th><th>Height</th><th>Anchors</th><th>Focal</th><th>Conf.</th><th>Frame</th><th>Notes</th></tr>
{% for w in r.walls %}<tr><td>{{ w.label }}</td><td>{{ w.width_m or "—" }}</td><td>{{ w.height_m or "—" }}</td><td>{{ w.anchors|join(", ") }}</td>
<td>{{ w.focal_length_source }}</td><td>{{ w.confidence }}</td><td><a href="{{ w.frame_ref.split('#')[0] }}">{{ w.frame_ref }}</a></td><td>{{ w.notes|join("; ") }}</td></tr>{% endfor %}</table>

<h2>Books ({{ p.books|length }})</h2>
<table><tr><th></th><th>ID</th><th>Shelf / pos.</th><th>Status</th><th>Title · author · edition</th><th>Spine read</th><th class="num">H × T cm</th>
<th class="num">Replacement</th><th class="num">Used</th><th>Evidence</th></tr>
{% for b in p.books %}<tr>
<td><img class="crop" src="{{ b.crop }}" alt=""></td><td>{{ b.id }}</td><td>{{ b.shelf }} #{{ b.position }}</td>
<td><span class="chip {{ b.status }}">{{ b.status }}</span>{% if b.id_confidence %}<div class="muted">id {{ b.id_confidence }}</div>{% endif %}</td>
<td>{% if b.title %}<b>{{ b.title }}</b><br>{{ b.author }}{% if b.edition %}<br><span class="muted">{{ b.edition }} {{ b.isbn }}</span>{% endif %}
{% if b.catalog %}<br><a class="muted" href="{{ b.catalog.url }}">catalogue</a>{% endif %}{% else %}<span class="muted">—</span>{% endif %}
{% if b.appraisal_reasons %}<div class="muted">{{ b.appraisal_reasons|join("; ") }}</div>{% endif %}</td>
<td class="muted">{{ b.spine_text_read.title }} {{ b.spine_text_read.author }} ({{ b.spine_text_read.legibility }})</td>
<td class="num">{% if b.spine_height_cm %}{{ b.spine_height_cm }} × {{ b.spine_thickness_cm }}<div class="muted">{{ b.dimension_method }}</div>{% else %}—{% endif %}</td>
<td class="num">{% if b.replacement_cost.amount is not none %}<a href="{{ b.replacement_cost.url }}">{{ money(b.replacement_cost.amount) }}</a>{% if b.replacement_cost.converted %}<div class="muted">converted</div>{% endif %}{% else %}—{% endif %}</td>
<td class="num">{% if b.used_value.amount is not none %}<a href="{{ b.used_value.url }}">{{ money(b.used_value.amount) }}</a>{% else %}—{% endif %}</td>
<td class="muted"><a href="{{ b.frame_ref.split('#')[0] }}">{{ b.frame_ref }}</a>{% if b.replacement_cost.retrieved_at %}<br>priced {{ b.replacement_cost.retrieved_at[:10] }}{% endif %}</td>
</tr>{% endfor %}</table>

<h2>Other contents ({{ p['items']|length }})</h2>
<table><tr><th></th><th>ID</th><th>Category</th><th>Description</th><th>Brand / model</th><th>Status</th><th class="num">Replacement (low – high)</th><th>Source</th><th>Frame</th></tr>
{% for i in p['items'] %}<tr><td><img class="crop" src="{{ i.crop }}" alt=""></td><td>{{ i.id }}</td><td>{{ i.category }}</td><td>{{ i.description }}<div class="muted">{{ i.material }}</div></td>
<td>{{ i.brand_model or "—" }}</td><td><span class="chip {{ i.status }}">{{ i.status }}</span></td>
<td class="num">{% if i.replacement_cost.low is not none %}{{ money(i.replacement_cost.low) }} – {{ money(i.replacement_cost.high) }}{% else %}—{% endif %}</td>
<td class="muted">{% if i.replacement_cost.url %}<a href="{{ i.replacement_cost.url }}">{{ i.replacement_cost.source }}</a> {{ i.replacement_cost.retrieved_at[:10] }}{% else %}{{ i.replacement_cost.note }}{% endif %}</td>
<td class="muted"><a href="{{ i.frame_ref.split('#')[0] }}">{{ i.frame_ref }}</a></td></tr>{% endfor %}</table>

{% if p.second_country %}<h2>Second country: {{ p.second_country.country }} ({{ p.second_country.currency }})</h2>
<p class="muted">{{ p.second_country.note }}</p>
<table><tr><th>ID</th><th>Title</th><th>Home replacement / used</th><th>{{ p.second_country.country }} replacement</th><th>{{ p.second_country.country }} used</th></tr>
{% for b in p.second_country.books %}<tr><td>{{ b.id }}</td><td>{{ b.title }}</td>
<td>{{ b.home.replacement if b.home.replacement is not none else "n/a" }} / {{ b.home.used if b.home.used is not none else "n/a" }} {{ b.home.currency }}</td>
<td>{% if b.replacement_cost.amount is not none %}<a href="{{ b.replacement_cost.url }}">{{ b.replacement_cost.amount }}</a>{% if b.replacement_cost.converted %} (converted){% endif %}{% else %}n/a{% endif %}</td>
<td>{% if b.used_value.amount is not none %}<a href="{{ b.used_value.url }}">{{ b.used_value.amount }}</a>{% if b.used_value.converted %} (converted){% endif %}{% else %}n/a{% endif %}</td></tr>{% endfor %}
<tr><th colspan="3">Totals (priced lines only)</th><th>{{ p.second_country.totals.replacement_cost.amount }}</th><th>{{ p.second_country.totals.used_value.amount }}</th></tr></table>{% endif %}
<h2>Review queue ({{ p.review_queue|length }})</h2>
<table><tr><th>Line</th><th>Reason</th></tr>{% for q in p.review_queue %}<tr><td>{{ q.ref_id }}</td><td>{{ q.reason }}</td></tr>{% endfor %}</table>

{% if p.excluded_books %}<h2>Excluded by the policyholder ({{ p.excluded_books|length }})</h2>
<table>{% for b in p.excluded_books %}<tr><td>{{ b.id }}</td><td>{{ b.title or b.spine_text_read.title or "unidentified" }}</td><td>{{ b.frame_ref }}</td></tr>{% endfor %}</table>{% endif %}

{% if p.metrics %}<h2>Cost and latency</h2>
<p>Time to packet after sweep end: <b>{{ p.metrics.time_to_packet_s }} s</b>. Cost: <b>${{ p.metrics.cost_usd }}</b>
{% if p.metrics.cost_unpriced_buckets %}<span class="muted">(token rates not configured for: {{ p.metrics.cost_unpriced_buckets|join(", ") }})</span>{% endif %}</p>
<table><tr><th>Stage</th><th class="num">Calls</th><th class="num">Total s</th><th class="num">p50 s</th><th class="num">Max s</th></tr>
{% for name, s in p.metrics.latency_by_stage|dictsort %}<tr><td>{{ name }}</td><td class="num">{{ s.calls }}</td><td class="num">{{ s.total_s }}</td><td class="num">{{ s.p50_s }}</td><td class="num">{{ s.max_s }}</td></tr>{% endfor %}</table>
<p class="muted">Tokens in {{ p.metrics.tokens_in }} · out {{ p.metrics.tokens_out }} · API calls {{ p.metrics.api_calls }}</p>{% endif %}
</body></html>
"""


def write_report(packet: dict, path: Path) -> None:
    env = Environment(autoescape=select_autoescape(["html"]))
    cur = packet.get("sweep", {}).get("currency", "")

    def money(v):
        return "—" if v is None else f"{v:,.2f} {cur}"

    html = env.from_string(TEMPLATE).render(p=packet, t=packet["totals"], money=money)
    path.write_text(html)
