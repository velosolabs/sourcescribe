"""Generate a self-contained HTML player for transcripts with synced audio."""

from __future__ import annotations

import json
import html as html_module
from pathlib import Path
from typing import Any

from sourcescribe.outputs import TranscriptEntry, _format_time_short


def write_player(
    entries: list[TranscriptEntry],
    output_path: Path,
    audio_filename: str,
    title: str = "Transcript",
) -> Path:
    """Write a self-contained HTML player with embedded transcript data."""
    rows_json = json.dumps(
        [
            {
                "t": round(e.start, 1),
                "end": round(e.end, 1),
                "who": e.speaker or "",
                "text": e.text,
            }
            for e in entries
        ],
        ensure_ascii=False,
    )
    title_escaped = html_module.escape(title)
    audio_escaped = html_module.escape(audio_filename)
    page = _PLAYER_TEMPLATE.replace("{{TITLE}}", title_escaped)
    page = page.replace("{{AUDIO_SRC}}", audio_escaped)
    page = page.replace("{{ROWS_JSON}}", rows_json)
    output_path.write_text(page, encoding="utf-8")
    return output_path


_PLAYER_TEMPLATE = r"""<!doctype html>
<html lang="en-AU">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>{{TITLE}}</title>
<style>
:root{--bg:#fcfaf5;--lines:#d2dbd3;--ink:#182e37;--sec:#486168;--tone:#11635e;--control:#fffefa;--on:#e1eee6;--link:#165b56;--shadow:#14211d10;--ring:#a94913}
@media(prefers-color-scheme:dark){:root{--bg:#122125;--lines:#375055;--ink:#f3f0e4;--sec:#b5cbd1;--tone:#90dbcb;--control:#1e3338;--on:#224541;--link:#b0ece0;--shadow:#0003;--ring:#ffbf78}}
*{box-sizing:border-box}
body{margin:auto;background:var(--bg);color:var(--ink);font:16px/1.54 system-ui,sans-serif;max-width:1020px;padding:0 4% 5rem}
header{padding:2.5rem 0 1rem}
h1{font:normal 2.4rem/1.12 Georgia,serif;margin:.55rem 0 1.1rem;letter-spacing:-.025em}
header p{color:var(--sec);font-size:.95rem;margin:1rem 0}
.controls{background:var(--bg);position:sticky;top:0;z-index:3;padding:.75rem 0 .6rem;border-top:1px solid var(--lines);border-bottom:1px solid var(--lines);box-shadow:0 8px 8px -8px var(--shadow)}
audio{width:100%;height:45px;display:block;accent-color:var(--tone)}
.controls>div{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:12px;align-items:end;margin:8px 0 0}
label{display:flex;flex-direction:column;min-width:0;color:var(--sec);font-size:.78rem;font-weight:600;gap:4px}
input,select{font:inherit;color:var(--ink);background:var(--control);height:39px;border:1px solid var(--lines);border-radius:8px;padding:0 9px;width:100%;font-weight:400;font-size:.91rem}
input:focus-visible,select:focus-visible,button:focus-visible{outline:3px solid var(--ring);outline-offset:2px}
select{cursor:pointer}
button{cursor:pointer;display:inline-flex;align-items:center;justify-content:center;color:var(--tone);width:34px;height:34px;padding:0;border-radius:50%;border:1px solid var(--lines);background:var(--control)}
button:hover{background:var(--on);border-color:var(--tone)}
table{width:100%;border-spacing:0;table-layout:fixed;border-collapse:collapse;margin-top:.5rem}
td,th{border-bottom:1px solid var(--lines);text-align:left;padding:11px 6px;vertical-align:top}
th:first-child{width:9.7rem}th:last-child,td:last-child{text-align:right;width:5rem}
thead th{font-size:.73rem;letter-spacing:.1em;color:var(--tone);font-weight:700;text-transform:uppercase;padding-bottom:10px}
td:first-child{font:600 .84rem/1.5 system-ui;color:var(--tone);padding-top:14px}
time{color:var(--sec);font-size:.78rem;font-weight:450;display:block;font-variant-numeric:tabular-nums}
td:nth-child(2){font:1.05rem/1.55 Georgia,serif;overflow-wrap:anywhere}
tr.playing{background:var(--on);box-shadow:inset 3px 0 var(--tone)}
.playing button{background:var(--tone);color:var(--bg)}
mark{color:var(--ink);background:#f9e6bb;border-radius:3px}
@media(prefers-color-scheme:dark){mark{background:#694820}}
#status{font-size:.82rem;color:var(--sec);margin:12px 0}
#fail{color:#8c441f;margin:.25rem 0}
footer{padding-top:1.4rem;color:var(--sec);font-size:.9rem}
@media(max-width:730px){header{padding-top:1.5rem}h1{font-size:2rem}td,th{padding:10px 4px}th:first-child{width:5.9rem}th:last-child,td:last-child{width:3.5rem}td:first-child{font-size:.77rem}td:nth-child(2){font-size:1rem;line-height:1.5}time{font-size:.73rem}}
@media print{body{max-width:none;background:white;color:black}header p,.controls,#status,td:last-child,th:last-child,footer{display:none}tr{break-inside:avoid}td:nth-child(2){font-size:11pt}}
</style></head><body>
<header>
<h1>{{TITLE}}</h1>
<p>Click a play button to hear that line. Use the search box to find words in the transcript.</p>
</header>
<section class="controls" aria-label="Listening controls">
<audio id="sound" preload="metadata" controls src="{{AUDIO_SRC}}"></audio>
<p id="fail" hidden>Keep this HTML file beside the audio file in the same folder.</p>
<div>
<label>Find in transcript<input type="search" id="query" placeholder="Name or phrase"></label>
<label>Speed<select id="rate"><option value=".6">0.6×</option><option value=".75">0.75×</option><option value=".9">0.9×</option><option value="1" selected>1×</option><option value="1.15">1.15×</option><option value="1.3">1.3×</option><option value="1.5">1.5×</option></select></label>
</div></section>
<div role="status" id="status"></div>
<table aria-label="Transcript"><thead><tr><th scope="col">Speaker</th><th scope="col">Transcript</th><th scope="col">Play</th></tr></thead><tbody id="rows"></tbody></table>
<footer>Generated by <strong>SourceScribe</strong></footer>
<script>
(function(){
"use strict";
var ROWS={{ROWS_JSON}};
var audio=document.getElementById("sound");
var tbody=document.getElementById("rows");
var query=document.getElementById("query");
var rate=document.getElementById("rate");
var fail=document.getElementById("fail");
var status=document.getElementById("status");
var playingRow=null;

audio.addEventListener("error",function(){fail.hidden=false});

function fmt(s){var w=Math.max(0,Math.floor(s));var h=Math.floor(w/3600);var m=Math.floor((w%3600)/60);var sec=w%60;return h?(h+":"+String(m).padStart(2,"0")+":"+String(sec).padStart(2,"0")):(String(m).padStart(2,"0")+":"+String(sec).padStart(2,"0"))}

function buildRows(){
 var frag=document.createDocumentFragment();
 ROWS.forEach(function(r,i){
  var tr=document.createElement("tr");
  tr.dataset.t=r.t;tr.dataset.idx=i;
  var td1=document.createElement("td");
  td1.textContent=r.who||"";
  var time=document.createElement("time");
  time.textContent=fmt(r.t);td1.appendChild(time);
  var td2=document.createElement("td");
  td2.textContent=r.text;
  var td3=document.createElement("td");
  var btn=document.createElement("button");
  btn.setAttribute("aria-label","Play from "+fmt(r.t));
  btn.innerHTML='<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M4 2 L14 8 L4 14 Z"/></svg>';
  btn.addEventListener("click",function(){audio.currentTime=Math.max(0,r.t-1);audio.play()});
  td3.appendChild(btn);
  tr.appendChild(td1);tr.appendChild(td2);tr.appendChild(td3);
  frag.appendChild(tr);
 });
 tbody.appendChild(frag);
}
buildRows();

audio.addEventListener("timeupdate",function(){
 var t=audio.currentTime;
 var best=null;
 for(var i=0;i<ROWS.length;i++){
  if(ROWS[i].t<=t+0.3)best=i;
 }
 var rows=tbody.children;
 if(playingRow!==null&&playingRow<rows.length)rows[playingRow].classList.remove("playing");
 if(best!==null&&best<rows.length){rows[best].classList.add("playing");playingRow=best;if(!audio.paused){var rect=rows[best].getBoundingClientRect();if(rect.bottom>window.innerHeight||rect.top<0){rows[best].scrollIntoView({behavior:"smooth",block:"center"})}}}
});

rate.addEventListener("change",function(){audio.playbackRate=parseFloat(rate.value)||1});

query.addEventListener("input",function(){
 var q=query.value.trim().toLowerCase();
 var rows=tbody.children;
 var count=0;
 for(var i=0;i<rows.length;i++){
  var txt=(ROWS[i].text+" "+ROWS[i].who).toLowerCase();
  if(!q||txt.indexOf(q)>=0){rows[i].hidden=false;count++}else{rows[i].hidden=true}
 }
 status.textContent=q?(count+" of "+ROWS.length+" lines"):"";
});
})();
</script></body></html>"""
