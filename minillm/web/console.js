"use strict";
const $ = selector => document.querySelector(selector);
const esc = value => String(value ?? "—").replace(/[&<>"']/g, c =>
  ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[c]);
const pages = {
  overview:["训练总览","M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z"],
  jobs:["训练任务","M8 5h13M8 12h13M8 19h13M3 5h2M3 12h2M3 19h2"],
  models:["模型版本","M12 2 2 7l10 5 10-5z M2 12l10 5 10-5M2 17l10 5 10-5"],
  experiments:["实验排名","M3 20h18M5 17V9M12 17V3M19 17v-5"],
  dags:["工作流","M3 9h6v6H3z M15 3h6v6h-6z M15 15h6v6h-6z M9 12h3V6h3M12 12v6h3"]
};
const labels = {
  running:"运行中",succeeded:"已完成",failed:"失败",queued:"排队中",paused:"已暂停",pausing:"暂停中",pending:"等待中",
  cancelled:"已取消",skipped:"已跳过",rejected:"未达标",interrupted:"已中断",starting:"启动中",
  stopping:"停止中",stopped:"已停止",active:"已激活",reserved:"已预约",free:"空闲",ready:"就绪",
  registering:"注册中",evaluating:"评测中",activating:"激活中",loading:"加载中",draining:"切换中",canary:"灰度中",rolled_back:"已回退"
};
const actions = {job_pause:"暂停",job_resume:"恢复",job_cancel:"取消",model_activate:"激活",model_rollback:"回滚"};
let token = "", page = "overview", data, automatic = true, busy = false, pending = null, epoch = 0;
const selected = {job:"",experiment:"",dag:"",filter:""};
const fmt = (x, places=3) => Number.isFinite(x) ? x.toFixed(places) : "—";
const empty = msg => `<p class="empty">${esc(msg)}</p>`;
const card = (name,n,sub) => `<div class="card"><p>${esc(name)}</p><b>${esc(n)}</b><small>${esc(sub)}</small></div>`;
const panel = (name,body,extra="") => `<section><div class="bar"><h2>${esc(name)}</h2>${extra}</div>${body}</section>`;
const table = (header,rows) => rows.length ? `<div class="scroll"><table><thead><tr>${header.map(x=>`<th>${esc(x)}</th>`).join("")}</tr></thead>
  <tbody>${rows.map(row=>`<tr>${row.map(x=>`<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table></div>` : empty("暂无记录");
const stats = pairs => `<div class="data">${pairs.map(([k,v])=>`<div><small>${esc(k)}</small><b>${esc(v)}</b></div>`).join("")}</div>`;
function badge(status){
  const kind = ["succeeded","active","free","ready"].includes(status) ? "good" :
    ["failed","interrupted","rejected"].includes(status) ? "bad" :
    ["queued","paused","reserved"].includes(status) ? "warn" : ["running","starting","evaluating"].includes(status) ? "live" : "";
  return `<span class="badge ${kind}">${esc(labels[status] ?? status)}</span>`;
}
function selector(key, items, label){
  return `<select aria-label="${label}" data-select="${key}">${items.map(([v,text])=>
    `<option value="${esc(v)}" ${v===selected[key]?"selected":""}>${esc(text)}</option>`).join("")}</select>`;
}
function action(name,id=""){
  if(!data.actions.includes(name)) return "";
  return `<button class="${["job_cancel","model_rollback"].includes(name)?"danger":""}" data-action="${name}" data-id="${esc(id)}">${actions[name]}</button>`;
}
function jobLink(id){
  return `<button class="link" data-job="${esc(id)}">${esc(id)}</button>`;
}
async function request(path, payload){
  const res = await fetch(path, {
    method:payload?"POST":"GET", cache:"no-store", redirect:"error",
    headers:{Authorization:`Bearer ${token}`,"Content-Type":"application/json"},
    body:payload ? JSON.stringify(payload) : undefined
  });
  if(res.status===401 && !$("#workspace").hidden){
    token="";
    location.reload();
  }
  const result = await res.json();
  if(!res.ok || !result.success) throw Error(result.error?.message ?? `请求失败 ${res.status}`);
  return result.data;
}
const call = (name,args) => request("/v1/call",{name,arguments:args});

function chart(rows){
  const points = rows.filter(r=>Number.isFinite(r.loss) && Number.isFinite(r.global_step));
  if(!points.length) return empty("训练开始记录指标后将在此显示损失曲线");
  const losses = points.map(r=>r.loss);
  const min = Math.min(...losses), max = Math.max(...losses);
  const padding = (max-min)*0.12 || Math.max(.01,Math.abs(max)*.05);
  const lo = min-padding, hi = max+padding;
  const start = points[0].global_step, end = points.at(-1).global_step;
  const x = step => 60 + 490*(step-start)/(end-start || 1);
  const y = loss => 15 + 170*(hi-loss)/(hi-lo);
  const line = points.map(p=>`${x(p.global_step)},${y(p.loss)}`).join(" ");
  const ticks = Array.from({length:5},(_,i)=>hi-i*(hi-lo)/4);
  return `<svg class="chart" viewBox="0 0 570 218" role="img" aria-label="训练损失随步数变化">
    <defs><linearGradient id="fill" x2="0" y2="1"><stop stop-color="#14aa8d" stop-opacity=".24"/><stop offset="1" stop-color="#14aa8d" stop-opacity=".01"/></linearGradient></defs>
    ${ticks.map(t=>`<line x1="60" x2="550" y1="${y(t)}" y2="${y(t)}"/><text x="50" y="${y(t)+4}" text-anchor="end">${fmt(t)}</text>`).join("")}
    <polygon fill="url(#fill)" points="60,185 ${line} ${x(end)},185"/>
    <polyline fill="none" stroke="#078576" stroke-width="2.5" points="${line}"/>
    ${points.map(p=>`<circle cx="${x(p.global_step)}" cy="${y(p.loss)}" r="${points.length>50?2:4}" fill="#078576"><title>步数 ${p.global_step} · Loss ${p.loss}</title></circle>`).join("")}
    <text x="60" y="208">第 ${start} 步</text>${end===start?"":`<text x="550" y="208" text-anchor="end">第 ${end} 步</text>`}</svg>`;
}
function training(job,metrics){
  if(!job) return panel("训练损失",empty("暂无训练任务，请先通过 CLI 或 Agent 提交任务"));
  const p = metrics.latest || {};
  return panel("训练损失",stats([["Loss",fmt(p.loss ?? job.loss,4)],["训练步数",`${p.global_step??0} / ${p.total_steps??"—"}`],
    ["样本 / 秒",fmt(p.samples_per_second,1)],["剩余秒数",fmt(p.eta_seconds,0)]])+chart(metrics.history),
    selector("job",data.jobs.filter(j=>page!=="jobs"||!selected.filter||j.status===selected.filter).map(j=>[j.job_id,j.job_id]),"查看任务指标"));
}
function jobTable(rows,full){
  return table(["任务名称","阶段","设备","训练状态","工作流","步数","Loss",...(full?["操作"]:[])],rows.map(j=>{
    let controls = "";
    if(["running","queued"].includes(j.status)) controls += action("job_pause",j.job_id);
    if(["paused","failed","interrupted"].includes(j.status) && j.can_resume) controls += action("job_resume",j.job_id);
    if(["running","queued","paused"].includes(j.status)) controls += action("job_cancel",j.job_id);
    if(j.cancel_requested || j.pause_requested) controls = j.cancel_requested?"取消中":"暂停中";
    return [jobLink(j.job_id),esc(j.stage),esc(j.device),badge(j.status),j.workflow?badge(j.workflow):"—",
      esc(j.progress?.global_step),fmt(j.progress?.loss??j.loss,4),...(full?[controls||"—"]:[])];
  }));
}
function overview(job,metrics){
  const {resources:r,queue:q,jobs,services,models} = data;
  const used = r.gpus.filter(g=>g.reserved).length;
  const active = models.find(m=>m.active);
  const cards = card("训练中",q.running.length,`并发上限 ${q.max_running||"不限"}`)+
    card("队列等待",q.queued.length,`共 ${jobs.length} 个训练任务`)+
    card("GPU 预约",`${used} / ${r.gpus.length}`,r.quota?`租户占用 ${r.quota.reserved_gpus} / ${r.quota.max_gpus}`:`${r.cpu_threads??"—"} 个 CPU 线程`)+
    card("注册版本",models.length,active?`当前版本 ${active.name}`:"暂无激活版本");
  const devices = r.gpus.map(g=>`<div class="item"><div>${esc(g.device)} · ${esc(g.name)}<p>${fmt(g.total_memory_bytes/1073741824,1)} GiB</p></div>${badge(g.reserved?"reserved":"free")}</div>`).join("");
  const servers = services.map(s=>{
    const d=s.deployment, c=d?.canary;
    const details=c?`<p>候选 ${esc(c.candidate)} · ${esc(c.percent)}% · 成功 ${esc(c.succeeded)}/${esc(c.samples)}</p>
      <p>错误 ${esc(c.errors)} · P95 ${fmt(c.p95_ms,1)} ms</p>`:"";
    return `<div class="item"><div>${esc(s.name)}<p>${d?esc(d.version)+" · "+esc(labels[d.status]??d.status):"固定版本"}</p>${details}</div>${badge(s.status)}</div>`;
  }).join("");
  return `<div class="cards">${cards}</div><div class="split">${training(job,metrics)}
    <div class="stack">${panel("计算资源",devices||empty("未检测到可见 GPU"),`<small>CPU · ${esc(r.cpu_threads)} 线程</small>`)}
    ${panel("推理服务",servers||empty("暂无常驻推理服务"))}</div></div>`+
    panel("任务概览",jobTable(jobs.slice(0,6),false),'<button class="link" data-page="jobs">查看全部 →</button>');
}
function tasks(job,metrics){
  const rows = data.jobs.filter(j=>!selected.filter||j.status===selected.filter);
  const filter = selector("filter",[["","全部状态"],...Array.from(new Set(data.jobs.map(j=>j.status)),s=>[s,labels[s]??s])],"筛选状态");
  const queued = data.queue.queued.find(q=>q.job_id===job?.job_id);
  const detail = job ? panel("任务详情",`<div class="item">${esc(job.job_id)} ${badge(job.status)}</div>`+
    stats([["架构",job.architecture],["设备",job.device],["进程数",job.world_size],["阶段",job.stage]])+
    (queued?`<p>队列位置 ${esc(queued.position)} · ${esc(queued.reason)}</p>`:"")+
    (job.error?`<pre>${esc(job.error)}</pre>`:"")+'<button id="logs">查看日志</button><pre hidden id="events"></pre>'):"";
  return panel("任务列表",jobTable(rows,true),filter)+`<div class="split">${training(job,metrics)}${detail}</div>`;
}
function models(){
  const rows = data.models.map(m=>[esc(m.name),esc(m.kind),esc(m.architecture),esc(m.aliases.join(", ")||"—"),esc(m.created),
    m.active?badge("active"):action("model_activate",m.name)||"—"]);
  return panel("注册模型",table(["版本","类型","架构","别名","注册时间 · UTC","状态 / 操作"],rows),
    data.models.some(m=>m.active)?action("model_rollback"):"");
}
function experiments(){
  const exp = data.experiments.find(x=>x.name===selected.experiment) || data.experiments[0];
  if(!exp) return panel("实验排名",empty("暂无实验记录"));
  selected.experiment = exp.name;
  const rank = id => exp.ranking?.indexOf(id) ?? -1;
  const rows = [...exp.results].sort((a,b)=>(rank(a.job_id)<0?Infinity:rank(a.job_id))-(rank(b.job_id)<0?Infinity:rank(b.job_id)))
    .map(r=>[rank(r.job_id)<0?"—":rank(r.job_id)+1,jobLink(r.job_id),badge(r.status),
      esc(Object.entries(r.parameters).map(([k,v])=>`${k}=${v}`).join(" · ")),fmt(r.scores[exp.metric],4)]);
  return panel("参数实验",badge(exp.status)+stats([["已评测",`${exp.results.length} / ${exp.trials}`],["主指标",exp.metric],["最佳版本",exp.best],["已激活",exp.activated]])+
    table(["排名","任务","状态","参数组合","指标值"],rows)+(exp.error?`<pre>${esc(exp.error)}</pre>`:""),
    selector("experiment",data.experiments.map(x=>[x.name,x.name]),"选择实验"));
}
function graph(nodes){
  const pos = new Map(), counts = [];
  let edges="", boxes="";
  for(const n of nodes){
    const col = n.needs.reduce((level,k)=>Math.max(level,pos.get(k).col+1),0);
    const x=18+210*col, y=16+100*(counts[col]||0);
    counts[col]=(counts[col]||0)+1;
    pos.set(n.name,{x,y,col});
    for(const dep of n.needs){
      const p=pos.get(dep), a=p.x+158,b=p.y+34;
      edges+=`<path d="M${a} ${b} C${a+28} ${b},${x-28} ${y+34},${x-4} ${y+34}" stroke="#91a6b9" fill="none" stroke-width="1.6" marker-end="url(#arrow)"/>`;
    }
    const color=({succeeded:"#06846c",failed:"#c04141",running:"#2960c4",rejected:"#ab5217"})[n.status]||"#8294a5";
    boxes+=`<g transform="translate(${x} ${y})"><title>${esc(n.name)}</title><rect width="158" height="68" fill="white" rx="9" stroke="${color}"/>
      <text class="name" x="14" y="26">${esc(n.name.length>15?n.name.slice(0,13)+"…":n.name)}</text>
      <circle cx="18" cy="47" r="4" fill="${color}"/><text x="29" y="51">${esc(labels[n.status]??n.status)}</text></g>`;
  }
  return `<div class="scroll"><svg role="img" aria-label="工作流依赖图" class="graph" width="${counts.length*210}" height="${Math.max(...counts)*100+6}">
    <defs><marker id="arrow" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto"><path d="M0 0 L6 3 L0 6Z" fill="#91a6b9"/></marker></defs>${edges}${boxes}</svg></div>`;
}
function workflows(){
  const dag = data.dags.find(x=>x.name===selected.dag)||data.dags[0];
  if(!dag) return panel("工作流",empty("暂无 DAG 记录"));
  selected.dag=dag.name;
  const rows=dag.nodes.map(n=>[esc(n.name),badge(n.status),esc(n.priority??0),
    n.retry_at?esc(new Date(n.retry_at*1000).toLocaleString()):"—",esc(n.needs.join(", ")||"—"),esc(n.when),
    n.job_id?jobLink(n.job_id):"—",esc(n.source),esc(n.history.at(-1)?.error??"—")]);
  return panel("依赖图",graph(dag.nodes),`<div class="actions">${badge(dag.status)}${selector("dag",data.dags.map(d=>[d.name,d.name]),"选择工作流")}</div>`)+
    panel("节点详情",table(["节点","状态","优先级","下次重试","依赖","条件","最近任务","模型来源","错误"],rows));
}
function notice(msg=""){
  $("#notice").hidden=!msg;
  $("#notice").textContent=msg;
}
async function refresh(){
  const ticket=++epoch;
  busy=true;
  try{
    const snapshot=await request("/v1/dashboard");
    if(ticket!==epoch)return;
    data=snapshot;
    const order = s => s==="running"?0:s==="queued"?1:2;
    data.jobs.sort((a,b)=>order(a.status)-order(b.status) ||
      (b.progress?.time||"").localeCompare(a.progress?.time||""));
    if(selected.filter && !data.jobs.some(j=>j.status===selected.filter))selected.filter="";
    const visible = page==="jobs" && selected.filter ? data.jobs.filter(j=>j.status===selected.filter) : data.jobs;
    const job=visible.find(j=>j.job_id===selected.job)||visible[0];
    selected.job=job?.job_id||"";
    const metrics = job && ["overview","jobs"].includes(page) ?
      await call("job_metrics",{job_id:job.job_id,limit:200}) : null;
    if(ticket!==epoch)return;
    const render={overview,jobs:tasks,models,experiments,dags:workflows}[page];
    const content=render(job,metrics);
    $("#identity").textContent=data.user;
    $("#role").textContent=({viewer:"只读用户",trainer:"训练员",operator:"运维管理员"})[data.role];
    $("#tenant").textContent=data.tenant||"默认工作区";
    $("#title").textContent=pages[page][0];
    $("#stamp").textContent=`更新于 ${new Date().toLocaleTimeString("zh-CN",{hour12:false})}`;
    document.querySelectorAll("nav button").forEach(b=>b.setAttribute("aria-current",b.dataset.page===page?"page":"false"));
    const offsets=Array.from(document.querySelectorAll(".scroll"),el=>el.scrollLeft);
    $("#view").innerHTML=content;
    document.querySelectorAll(".scroll").forEach((el,i)=>el.scrollLeft=offsets[i]||0);
    $("#login").hidden=true;
    $("#workspace").hidden=false;
    $("#token").value="";
    notice();
  }catch(e){
    if(ticket!==epoch)return;
    if($("#workspace").hidden){
      $("#error").className="bad";
      $("#error").textContent=e.message;
      token="";
    }else notice(`更新失败 · ${e.message}`);
  }finally{if(ticket===epoch)busy=false;}
}
$("nav").innerHTML=Object.entries(pages).map(([key,[title,path]])=>
  `<button data-page="${key}"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"/></svg>${title}</button>`).join("");
$("#login").onsubmit=async e=>{
  e.preventDefault();
  token=$("#token").value.trim();
  $("#login button").disabled=true;
  await refresh();
  $("#login button").disabled=false;
};
$("#logout").onclick=()=>{token="";epoch++;location.reload();};
$("#refresh").onclick=refresh;
$("#auto").onclick=()=>{
  automatic=!automatic;
  $("#auto").setAttribute("aria-pressed",String(automatic));
  if(automatic)refresh();
};
$("#view").onchange=e=>{
  const key=e.target.dataset.select;
  if(key){selected[key]=e.target.value;refresh();}
};
$("#workspace").addEventListener("click",async e=>{
  const button=e.target.closest("button");
  if(!button)return;
  const {job,action:name,id}=button.dataset;
  if(button.dataset.page || job){
    if(job){selected.job=job;selected.filter="";}
    page=button.dataset.page||"jobs";
    window.scrollTo(0,0);
    await refresh();
  }else if(button.id==="logs"){
    const area=$("#events");
    area.hidden=!area.hidden;
    if(area.hidden)return;
    area.textContent="正在读取日志…";
    try{
      const result=await call("job_logs",{job_id:selected.job,limit:30});
      area.textContent=result.lines.join("\n")||"暂无日志";
    }catch(err){area.textContent=err.message;}
  }else if(name){
    const model=name.startsWith("model_");
    pending={name,args:model?(id?{name:id}:{}):{job_id:id}};
    $("#question").textContent=model?
      `${id?`激活版本 ${id}`:"回滚到上一个激活版本"}？跟随激活版本的推理服务将自动切换。`:
      `确认${actions[name]}任务 ${id}？`;
    $("#confirm").showModal();
  }
});
$("#dismiss").onclick=()=>$("#confirm").close();
$("#apply").onclick=async()=>{
  const {name,args}=pending;
  $("#apply").disabled=true;
  $("#dismiss").disabled=true;
  try{
    await call(name,args);
    await refresh();
  }catch(e){notice(`操作失败 · ${e.message}`);}
  finally{
    $("#confirm").close();
    $("#apply").disabled=false;
    $("#dismiss").disabled=false;
  }
};
setInterval(()=>{
  if(token && automatic && !busy && !document.hidden && !$("#confirm").open &&
     !document.activeElement.matches("select") && !$("#events:not([hidden])"))refresh();
},5000);
