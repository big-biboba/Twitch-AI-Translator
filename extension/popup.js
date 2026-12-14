"use strict";
const $ = id => document.getElementById(id);
const targets = "ru en uk de fr es it pt pl ja ko zh ar be kk uz az hy ka tr cs sk bg sr hr sl ro hu nl sv da fi no el et lv lt he fa hi bn th vi id ms fil ta ur sw ca eu gl mn tg ky tt".split(" ");
const defaults = {font:"Arial",size:22,color:"#ffffff",stroke:1,strokeColor:"#000000",
  background:0,bgColor:"#000000",original:true};
const save = data => chrome.storage.local.set(data);
let state, base, library = [];
const message = text => $("message").textContent = text;

function preview() {
  const s = state.subtitleStyle;
  Object.assign($("sample").style, {
    fontFamily:s.font, fontSize:s.size+"px", color:s.color,
    webkitTextStroke:s.stroke+"px "+s.strokeColor,
    background:s.bgColor+Math.round(s.background*2.55).toString(16).padStart(2,"0")
  });
  for (const id of ["size","stroke","background","targetDelay","offsetCalibration"]) {
    $(id+"Val").textContent = $(id).value + (id==="background"?"%":id in defaults?" px":" с");
  }
}

function fill(select, id = "") {
  select.add(new Option("По умолчанию",""));
  for (const voice of library) select.add(new Option(voice.name,voice.id));
  if (id && !library.some(v=>v.id===id)) select.add(new Option("Недоступен · "+id,id));
  select.value = id;
}

let live = {}, playing;
const MAX_SPEAKERS = 8;
const limit = () => Math.min(state.diarization.count || MAX_SPEAKERS,MAX_SPEAKERS);

function setupDiarization(){
  const cfg = state.diarization;
  $("count").replaceChildren(new Option("Авто · до "+MAX_SPEAKERS,"0"));
  for(let n=1;n<=MAX_SPEAKERS;n++) $("count").add(new Option(String(n),String(n)));
  for(const key of ["count","window","verify","filterOverlap"]){
    const input=$(key), check=input.type==="checkbox";
    if(check) input.checked=cfg[key];
    else input.value=cfg[key];
    input.onchange=()=>{
      cfg[key]=check?input.checked:Number(input.value);
      if(cfg.count>MAX_SPEAKERS) cfg.count=0;
      live={};
      save({diarization:cfg});
      setupDiarization();
      profiles();
    };
  }
}

async function poll(){
  try{
    if($("voices").hidden) return;
    const [tab]=await chrome.tabs.query({active:true,currentWindow:true});
    live=await chrome.tabs.sendMessage(tab.id,{type:"voiceStatus"}) || {};
  }catch{live={};}
  finally{document.querySelectorAll(".sample").forEach(row=>row.refresh());}
}

function profiles() {
  const multi = state.multi;
  $("single").ariaPressed = String(!multi);
  $("multi").ariaPressed = String(multi);
  $("diarization").hidden=!multi;
  const active = state.profiles.slice(0,limit()).filter(p=>p.enabled!==false).length;
  $("speakerHeader").textContent=multi ? "Nemotron 3 · Активно "+active+" из "+limit() : "Один диктор";
  const root = $("profiles");
  root.replaceChildren();
  const items = multi ? state.profiles : [{voice:state.selectedVoice,clone:state.cloneVoice}];
  items.slice(0,multi?limit():1).forEach((item,i)=>{
    const card = document.createElement("section");
    card.innerHTML = '<label><b></b><select></select></label><label>Клонировать голос<input type="checkbox"></label>';
    card.querySelector("b").textContent = multi ? "Спикер "+(i+1) : "Диктор";
    const select = card.querySelector("select"), toggle = card.querySelector("input");
    fill(select,item.voice || "");
    toggle.checked = item.clone && !item.voice;
    select.options[0].text = toggle.checked?"Автоклон":"По умолчанию";
    function update(){
      item.locked=false;
      reset.disabled = !toggle.checked;
      item.voice = select.value;
      item.clone = toggle.checked;
      select.options[0].text = toggle.checked?"Автоклон":"По умолчанию";
      if (multi) save({profiles:items});
      else {
        state.selectedVoice = item.voice;
        state.cloneVoice = item.clone;
        save({selectedVoice:item.voice,cloneVoice:item.clone});
      }
    }
    const reset = document.createElement("button");
    reset.textContent = "↻ Переклонировать";
    reset.title = "Взять новый образец из активной трансляции";
    const line = document.createElement("div");
    line.className = "clone-line";
    card.lastElementChild.replaceWith(line);
    line.append(reset,toggle.parentElement);
    toggle.parentElement.firstChild.textContent = "Клон ";
    reset.disabled = !toggle.checked;
    reset.onclick = async()=>{
      reset.disabled = true;
      try {
        const [tab] = await chrome.tabs.query({active:true,currentWindow:true});
        const result = await chrome.tabs.sendMessage(tab.id,{type:"reclone",speaker:multi?i:null});
        if(result?.ok){
          live[multi?String(i):"single"]={state:"reset",seconds:0};
          row.refresh();
        }
        reset.textContent = result?.ok ? "Сбор начат заново" : "Включите озвучку";
      } catch {
        reset.textContent = "Откройте Twitch";
      } finally {
        setTimeout(()=>{reset.textContent="↻ Переклонировать";reset.disabled=!toggle.checked;},3000);
      }
    };
    toggle.onchange = ()=>{ if(toggle.checked) select.value=""; update(); };
    select.onchange = ()=>{ toggle.checked=false; update(); };
    if(multi){
      const on=document.createElement("input");
      on.type="checkbox";
      on.title="Использовать ячейку для распознавания и озвучки";
      on.ariaLabel=on.title;
      on.checked=item.enabled!==false;
      const title=card.querySelector("b");
      const heading=document.createElement("div");
      heading.className="speaker-line";
      card.firstElementChild.replaceWith(heading);
      heading.append(on,title,select);
      on.onchange=()=>{
        item.enabled=on.checked;
        save({profiles:items});
        delete live[String(i)];
        profiles();
      };
      card.classList.toggle("muted",!on.checked);
      if(!on.checked){
        select.disabled=true;
        select.replaceChildren(new Option("Отключено",""));
        line.hidden=true;
      }
    }
    const row=document.createElement("div");
    row.className="sample";
    const status=document.createElement("small");
    const listen=document.createElement("button"), lock=document.createElement("button");
    listen.textContent="▶ Слушать";
    lock.textContent="Закрепить";
    row.append(status,listen,lock);
    const info=()=>live[multi?String(i):"single"] || {};
    const key=()=>item.voice || (item.clone?info().id:"");
    row.refresh=()=>{
      const v=info();
      row.hidden=(multi && item.enabled===false) || (!item.clone && !item.voice);
      const seconds=Number(v.seconds||0).toFixed(1).replace(".",",");
      const labels={
        reset:"Ждём новую речь",waiting:"Ждём чистую речь · "+seconds+" с",
        checking:"Очищаем и проверяем…",registering:"Регистрация в OmniVoice…",
        rejected:"Не прошёл проверку · "+seconds+" с",matching:"Ждём совпадения голоса",
        error:"Ошибка регистрации или анализа",collecting:"Собрано "+seconds+" / 3,5 с"
      };
      status.textContent=item.locked?"Закреплён":item.voice?"Библиотека":
        v.id?(v.quality?v.quality+"/100 · "+v.duration+" с":"Образец готов"):
        multi && item.enabled===false?"Озвучка выключена":labels[v.state]||"Ждём речь";
      status.title="Оценка чистоты речи и сходства голосов. "+(v.cleaned?"Образец очищен fast-dpdfnet.":"");
      listen.disabled=!key();
      lock.hidden=!multi || (!!item.voice && !item.locked);
      lock.disabled=!key();
      lock.textContent=item.locked?"Открепить":"Закрепить";
    };
    listen.onclick=async()=>{
      if(playing) playing.pause();
      playing=new Audio(base+"/voices/"+encodeURIComponent(key())+"/sample");
      try{await playing.play();}catch{status.textContent="Аудио недоступно";}
    };
    lock.onclick=()=>{
      const sampleId=key();
      if(!sampleId) return;
      item.locked=!item.locked;
      item.voice=item.locked?sampleId:"";
      item.clone=!item.locked;
      if(item.voice && !library.some(v=>v.id===item.voice)) library.push({id:item.voice,name:"Образец "+(i+1)});
      save({profiles:items});
      profiles();
    };
    card.append(row);
    row.refresh();
    select.addEventListener("change",row.refresh);
    toggle.addEventListener("change",row.refresh);
    root.append(card);
  });
  const hint = document.createElement("p");
  hint.textContent = multi ? "Голоса назначаются только включённым ячейкам. Образцы очищаются в fast-dpdfnet. Для клона собираем от 3,5 с чистой речи из одной или нескольких реплик. Номера могут меняться между эфирами." :
    "Короткие реплики объединяются в образец от 3,5 с. Сохранённые образцы доступны в библиотеке.";
  root.append(hint);
}

async function request(path, options) {
  const res = await fetch(base+path, options);
  const data = await res.json();
  if (!res.ok) throw Error(data.detail || res.status);
  return data;
}

async function refresh(){
  try {
    library = (await request("/voices")).voices;
    $("connection").textContent="Подключено";
    $("connection").className="online";
    $("library").replaceChildren(...library.map(v=>new Option(v.name,v.id)));
    $("remove").disabled=!library.length;
    profiles();
  } catch(e) {
    $("connection").textContent="Нет связи";
    $("connection").className="";
    message("Сервер голосов недоступен. Проверьте запуск бэкенда.");
  }
}

async function init(){
  state = await chrome.storage.local.get({targetLanguage:"ru",subtitleStyle:{},enabled:true,multi:false,profiles:[],diarization:{},
    cloneVoice:false,selectedVoice:"",targetDelay:20,offsetCalibration:0,wsBase:"ws://127.0.0.1:8765/ws"});
  const languages = new Intl.DisplayNames(["ru"], {type:"language"});
  const label = code => {
    const name=languages.of(code);
    return name.charAt(0).toUpperCase()+name.slice(1);
  };
  const picker=$("targetLanguage");
  const sorted=targets.slice(2).sort((a,b)=>label(a).localeCompare(label(b),"ru"));
  for (const code of ["ru","en",...sorted]) picker.add(new Option(label(code),code));
  picker.value=targets.includes(state.targetLanguage)?state.targetLanguage:"ru";
  picker.onchange=()=>save({targetLanguage:picker.value});
  base = new URL(state.wsBase.replace(/^ws/,"http")).origin;
  state.diarization={count:0,window:30,verify:true,filterOverlap:true,...state.diarization};
  delete state.diarization.model;
  setupDiarization();
  state.profiles = Array.from({length:8},(_,i)=>({voice:"",clone:false,enabled:true,...state.profiles[i]}));
  state.subtitleStyle = {...defaults,...state.subtitleStyle};
  for (const id of [...Object.keys(defaults),"enabled","targetDelay","offsetCalibration"]){
    const input=$(id), style=id in defaults, source=style?state.subtitleStyle:state;
    if(input.type==="checkbox") input.checked=source[id];
    else input.value=source[id];
    input.oninput=()=>{
      source[id]=input.type==="checkbox"?input.checked:input.type==="range"?Number(input.value):input.value;
      save(style?{subtitleStyle:source}:{[id]:source[id]});
      preview();
    };
  }
  for(const name of ["general","voices"]) $(name+"Tab").onclick=()=>{
    for(const tab of ["general","voices"]){
      $(tab).hidden=tab!==name;
      $(tab+"Tab").ariaPressed=String(tab===name);
    }
  };
  $("generalTab").click();
  $("voicesTab").addEventListener("click",poll);
  setInterval(poll,1200);
  for(const name of ["single","multi"]) $(name).onclick=()=>{
    state.multi=name==="multi";
    save({multi:state.multi});
    profiles();
  };
  $("center").onclick=()=>save({subtitlePosition:null});
  $("refresh").onclick=()=>{message("");refresh();};
  $("remove").onclick=async()=>{
    const id=$("library").value;
    if(!id || !confirm("Удалить образец «"+$("library").selectedOptions[0].text+"»?")) return;
    try{
      await request("/voices/"+encodeURIComponent(id),{method:"DELETE"});
      if(state.selectedVoice===id) state.selectedVoice="";
      for(const p of state.profiles) if(p.voice===id) {p.voice="";p.locked=false;}
      await save({selectedVoice:state.selectedVoice,profiles:state.profiles});
      message("Образец удалён.");
      await refresh();
    }catch(e){message(e.message);}
  };
  $("upload").onclick=async()=>{
    const file=$("file").files[0],name=$("name").value.trim();
    if(!name||!file) return message("Введите название и выберите файл.");
    if(file.size>20*1024*1024) return message("Файл больше 20 МБ.");
    $("upload").disabled=true;
    message("Распознаём речь…");
    try{
      const data=await request("/voices?name="+encodeURIComponent(name),{method:"POST",body:file});
      $("file").value=$("name").value="";
      message("Голос добавлен. Выберите его у нужного спикера.");
      await refresh();
      $("library").value=data.id;
    }catch(e){message(e.message);}
    finally{$("upload").disabled=false;}
  };
  profiles();
  preview();
  await refresh();
}
init();
