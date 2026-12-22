'use strict'
const one = (s, root = document) => root.querySelector(s)
const all = s => document.querySelectorAll(s)
const csrf = one('meta[name=csrf]').content
const charts = []
const toast = message => {
  const t = one('#toast')
  t.textContent = message
  t.hidden = false
  clearTimeout(toast.timeout)
  toast.timeout = setTimeout(() => { t.hidden = true }, 4000)
}
function changeTheme(value) {
  localStorage.setItem('theme', value)
  setTheme(value)
  if (one('#preference')) one('#preference').value = value
  drawCharts()
}
one('.theme').onclick = () => changeTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark')
if (one('#preference')) {
  one('#preference').value = localStorage.getItem('theme') || 'system'
  one('#preference').onchange = e => changeTheme(e.target.value)
}
const menu = one('.menu')
if (menu) {
  menu.onclick = () => menu.setAttribute('aria-expanded', one('aside').classList.toggle('open'))
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && one('aside.open')) { menu.click(); menu.focus() }
  })
  one('main').addEventListener('click', () => { if (one('aside.open')) menu.click() })
}
function drawCharts() {
  charts.splice(0).forEach(c => c.destroy())
  if (!window.Chart) return
  const style = getComputedStyle(document.documentElement)
  Chart.defaults.color = style.getPropertyValue('--muted')
  Chart.defaults.borderColor = style.getPropertyValue('--line')
  all('canvas').forEach(canvas => {
    const line = canvas.dataset.line
    charts.push(new Chart(canvas, {
      type: line ? 'line' : 'doughnut',
      data: {
        labels: line ? JSON.parse(canvas.dataset.labels) : ['Functional', 'Needs repair', 'Non functional'],
        datasets: [{
          data: JSON.parse(line || canvas.dataset.pie),
          backgroundColor: line ? '#14b8a61c' : ['#13996c','#e8a024','#dc4956'],
          borderColor: line ? style.getPropertyValue('--accent') : style.getPropertyValue('--panel'),
          fill:true, tension:0.25, pointRadius:3, borderWidth:2
        }]
      },
      options: {
        responsive:true, maintainAspectRatio:false, animation:false, cutout:'72%',
        plugins:{legend:{display:false}},
        scales:line ? { y:{beginAtZero:true,ticks:{precision:0}}, x:{grid:{display:false},ticks:{maxTicksLimit:5}} } : {}
      }
    }))
  })
}
drawCharts()
window.lucide?.createIcons()
const password = one('input[name=password]')
const confirmInput = one('[name=confirm_password]')
one('[data-show]')?.addEventListener('click', e => {
  password.type = password.type === 'password' ? 'text' : 'password'
  e.target.textContent = password.type === 'password' ? 'Show' : 'Hide'
})
if (confirmInput) {
  password.oninput = confirmInput.oninput = () => {
    const p = password.value
    const score = p.length < 10 ? 0 : 1 + Number(p.length >= 14) + Number(/[A-Z]/.test(p) && /[a-z]/.test(p)) + Number(/[^a-z]/i.test(p))
    one('meter').value = score
    one('#strength').textContent = ['At least 10 characters','Weak','Fair','Good','Strong'][score]
    confirmInput.setCustomValidity(p === confirmInput.value ? '' : 'The passwords must match.')
  }
}
all('form:not(#upload):not(#predict)').forEach(form => {
  form.addEventListener('submit', e => {
    if (form.dataset.confirm && !confirm(form.dataset.confirm)) return e.preventDefault()
    if (e.submitter) e.submitter.disabled = true
  })
})
window.addEventListener('pageshow', () => all('form button:disabled').forEach(b => { b.disabled = false }))
async function api(url, record) {
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json','X-CSRF-Token':csrf},body:JSON.stringify(record)})
  const body = await r.json()
  if (!r.ok) throw Error(body.message || 'Check the submitted values.')
  return {body,id:r.headers.get('X-Prediction-ID')}
}
const form = one('#predict')
if (form) {
  one('#example').onclick = () => {
    const values = {id:50785, amount_tsh:0,date_recorded:'2013-02-04',funder:'Dmdd',gps_height:1996,installer:'DMDD',
      longitude:35.2907992,latitude:-4.05969643,num_private:0,basin:'Internal',region:'Manyara',region_code:21,district_code:3,
      lga:'Mbulu',ward:'Bashay',population:321,public_meeting:true,scheme_management:'Parastatal',permit:true,construction_year:2012,
      extraction_type:'other',management:'parastatal',payment:'never pay',water_quality:'soft',quantity:'seasonal',source:'rainwater harvesting',waterpoint_type:'other'}
    for (const [k,v] of Object.entries(values)) if (form.elements[k]) form.elements[k].value = String(v)
    toast('Example loaded. Review the fields before predicting.')
  }
  form.onsubmit = async e => {
    e.preventDefault()
    const record = {}
    for (const field of form.elements) {
      if (!field.name || field.name === 'csrf' || !field.value.trim()) continue
      record[field.name] = field.type === 'number' ? field.valueAsNumber : field.tagName === 'SELECT' ? field.value === 'true' : field.value.trim()
    }
    if (!Object.keys(record).some(k => k !== 'id')) return toast('Enter a field or load an example first.')
    e.submitter.disabled = true
    const status = one('[role=alert]',form)
    status.textContent = 'Estimating status…'
    try {
      const result = await api('/predict', record)
      location.assign('/predictions/'+result.id)
    } catch(err) { status.textContent = err.message; toast(err.message); e.submitter.disabled = false }
  }
}
document.addEventListener('click', async e => {
  const button = e.target.closest('.explain')
  if (!button) return
  const output = button.nextElementSibling
  button.disabled = true
  output.textContent = 'Calculating contributions…'
  try {
    const {body} = await api('/explain', JSON.parse(button.dataset.record))
    output.textContent = ''
    for (const [key,val] of Object.entries(body.contributions)) {
      const row = document.createElement('div')
      row.className = 'legend'
      row.textContent = key.replaceAll('_',' ')+'  '+(val>0?'+':'')+(val*100).toFixed(2)+' pp'
      output.append(row)
    }
    if (!output.children.length) output.textContent = 'No supplied fields to explain.'
    button.hidden = true
  } catch(err) { output.textContent = err.message; button.disabled = false }
})
const upload = one('#upload')
if (upload) {
  const drop = one('.drop'), file = one('[type=file]'), bar = one('progress'), status = one('[role=alert]',upload)
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('active') }
  drop.ondragleave = () => drop.classList.remove('active')
  drop.ondrop = e => { e.preventDefault(); file.files=e.dataTransfer.files; drop.ondragleave() }
  upload.onsubmit = e => {
    e.preventDefault()
    if (file.files[0].size > Number(file.dataset.limit)) { status.textContent = 'File too large.'; return }
    const req = new XMLHttpRequest()
    req.open('POST','/predict/csv')
    req.setRequestHeader('X-CSRF-Token',csrf)
    e.submitter.disabled = true
    bar.hidden = false
    status.textContent = 'Uploading…'
    req.upload.onprogress = event => { if (event.lengthComputable) bar.value = 100*event.loaded/event.total }
    req.upload.onload = () => { bar.removeAttribute('value'); status.textContent = 'Validating and predicting…' }
    req.onloadend = () => {
      const id = req.getResponseHeader('X-Batch-ID')
      if (req.status === 200 && id) return location.assign('/batch/'+id)
      bar.hidden = true
      e.submitter.disabled = false
      try { status.textContent = JSON.parse(req.responseText).message } catch { status.textContent = 'Upload failed. Please retry.' }
      toast(status.textContent)
    }
    req.send(new FormData(upload))
  }
}
const dialog = one('#drawer')
if (dialog) {
  one('[data-close]').onclick = () => dialog.close()
  all('a.details').forEach(link => link.onclick = async e => {
    if (e.ctrlKey || e.metaKey) return
    e.preventDefault()
    const box = one('div',dialog)
    box.textContent = 'Loading prediction…'
    dialog.showModal()
    try {
      const response = await fetch(link.href)
      const doc = new DOMParser().parseFromString(await response.text(),'text/html')
      const result = one('#result',doc)
      if (!result) throw Error()
      box.replaceChildren(result)
      window.lucide?.createIcons()
    } catch { box.textContent = 'Unable to load this record. Refresh and try again.' }
  })
}
