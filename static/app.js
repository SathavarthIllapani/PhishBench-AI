"use strict";
const $=id=>document.getElementById(id);
let report=null;
const pct=v=>v==null?"—":(100*v).toFixed(1)+"%";
const dec=v=>v==null?"—":Number(v).toFixed(3);
const node=(tag,text,cls)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;};
const clear=id=>$(id).replaceChildren();
function metric(label,value){const e=node("div",undefined,"stat");e.append(node("span",label),node("strong",value));return e;}
function bar(label,value,display,cls=""){const r=node("div",undefined,"barrow");const track=node("div",undefined,"track");const fill=node("b",undefined,cls);fill.style.width=Math.max(0,Math.min(100,value*100))+"%";track.append(fill);r.append(node("span",label),track,node("span",display));return r;}
function render(r){
 report=r; $("export").disabled=false;
 $("banner").textContent=(r.synthetic?"SYNTHETIC DEMO — not real phishing detection evidence. ":"Imported data — provenance is user-supplied. ")+r.split_detail;
 clear("summary");$("summary").append(metric("Dataset rows",r.audit.rows.toLocaleString()),metric("Phishing share",pct(r.audit.phishing_rate)),metric("Held-out test rows",r.test.rows.toLocaleString()));
 clear("distribution");for(const [label,v] of [["Full dataset",r.audit],["Training",r.train],["Held-out test",r.test]]){const e=bar(label,v.phishing_rate,pct(v.phishing_rate));e.classList.add("dist");$("distribution").append(e);}
 clear("models");clear("bars");clear("modelSelect");
 r.models.forEach((m,i)=>{
  const tr=node("tr");[m.name,dec(m.f1),pct(m.recall),pct(m.false_positive_rate),dec(m.pr_auc),dec(m.roc_auc)].forEach((v,j)=>tr.append(node("td",v,j===0&&m.name.includes("weighted")?"weighted":"")));$("models").append(tr);
  const p=node("div",undefined,"pair");p.append(node("strong",m.name),bar("Recall",m.recall,pct(m.recall)),bar("False alarms",m.false_positive_rate,pct(m.false_positive_rate),"risk"));$("bars").append(p);
  const opt=node("option",m.name);opt.value=String(i);$("modelSelect").append(opt);
 });
 clear("warnings");r.warnings.forEach(w=>$("warnings").append(node("li",w)));
 if(r.discarded_rows)$("warnings").append(node("li",r.discarded_rows+" rows excluded to keep group or domain boundaries disjoint."));
 $("fingerprint").textContent="Seed "+r.seed+" · "+r.features+" numeric features · "+r.fingerprint.slice(0,20)+"…";
 detail();
}
function detail(){
 if(!report)return;const m=report.models[Number($("modelSelect").value)];if(!m)return;
 clear("matrix");const grid=node("div",undefined,"matrix-grid");for(const [label,v,warn] of [["Legitimate → legitimate (TN)",m.confusion.tn,false],["Legitimate → phishing (FP)",m.confusion.fp,true],["Phishing → legitimate (FN)",m.confusion.fn,true],["Phishing → phishing (TP)",m.confusion.tp,false]]){const cell=node("div",undefined,"cell"+(warn?" warn":""));cell.append(node("span",label),node("strong",String(v)));grid.append(cell);}$("matrix").append(grid);
 $("importanceType").textContent=m.importance_type;clear("importance");const max=Math.max(...m.importance.map(v=>v.weight),.00001);m.importance.forEach(v=>$("importance").append(bar(v.feature,v.weight/max,dec(v.weight))));
 clear("sourceRows");const sources=Object.entries(m.source_metrics||{});if(!sources.length){const tr=node("tr");const td=node("td","No source metadata supplied");td.colSpan=5;tr.append(td);$("sourceRows").append(tr);}
 for(const [s,v] of sources){const tr=node("tr");[s,v.rows,dec(v.f1),pct(v.recall),pct(v.false_positive_rate)].forEach(x=>tr.append(node("td",String(x))));$("sourceRows").append(tr);}
}
$("modelSelect").addEventListener("change",detail);
$("dataset").addEventListener("change",()=>{$("upload").hidden=$("dataset").value!=="upload";$("split").value=$("dataset").value==="demo"?"source":"auto";$("holdLabel").hidden=$("split").value!=="source";});
$("split").addEventListener("change",()=>{$("holdLabel").hidden=$("split").value!=="source";});
$("form").addEventListener("submit",async e=>{
 e.preventDefault();$("run").disabled=true;$("run").textContent="Training…";$("error").textContent="";
 try{const upload=$("dataset").value==="upload";const file=$("file").files[0];if(upload&&!file)throw new Error("Choose a CSV file.");if(upload&&file.size>40_000_000)throw new Error("File exceeds 40 MB. Use the CLI or prepare a subset.");
 const payload={csv_text:upload?await file.text():null,label_column:upload?$("label").value:"label",phishing_value:upload?$("positive").value:"1",split:$("split").value,holdout:$("holdout").value||null,seed:Number($("seed").value)};
 const response=await fetch("/api/experiment",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});const body=await response.json();if(!response.ok)throw new Error(typeof body.detail==="string"?body.detail:"Experiment failed. Check settings and CSV labels.");render(body);
 }catch(e){$("error").textContent=e.message;}finally{$("run").disabled=false;$("run").textContent="Run benchmark";}
});
$("export").addEventListener("click",()=>{if(!report)return;const blob=new Blob([JSON.stringify(report,null,2)],{type:"application/json"});const url=URL.createObjectURL(blob);const a=node("a");a.href=url;a.download="phishbench-experiment.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
fetch("/api/demo").then(r=>{if(!r.ok)throw new Error("Demo results missing");return r.json();}).then(render).catch(e=>{$("banner").textContent=e.message+" — run a new benchmark.";});
