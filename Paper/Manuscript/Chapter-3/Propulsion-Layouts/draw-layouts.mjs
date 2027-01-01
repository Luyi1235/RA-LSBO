// RA-LSBO, Figs. 6 and 7. Illustrative projection, not aerodynamic geometry.
// Run "node draw-layouts.mjs" for SVG or add --png for 600 dpi PNG files.
import fs from 'node:fs'
import { execFileSync } from 'node:child_process'
import { join } from 'node:path'

const args = process.argv.slice(2)
const png = args.includes('--png')
const out = args.find(arg => arg.startsWith('--out='))?.slice(6) || '.'
const only = args.find(arg => arg.startsWith('--fig='))?.slice(6) ?? 'both'
if (!['6', '7', 'both'].includes(only) ||
    args.some(arg => !/^--(png|out=.+|fig=(6|7|both))$/.test(arg))) {
  throw new Error('Usage: node draw-layouts.mjs [--fig=6|7|both] [--png] [--out=folder]')
}
fs.mkdirSync(out, { recursive: true })

// Keep the same orthographic projection and scale for the six panels.
const D = Math.PI / 180, A = 20 * D, E = 32 * D
const ca = Math.cos(A), sa = Math.sin(A), se = Math.sin(E), ce = Math.cos(E)
const ang = Math.atan(sa / (se * ca)) / D
const r = v => +v.toFixed(3)
const p = ([x, y, z = 0]) => [r(x * ca + y * sa), r((x * sa - y * ca) * se - z * ce)]
const pt = arr => p(arr).join(' ')
const line = (a, b) => 'M' + pt(a) + ' L' + pt(b)
const ink = '#233547', edge = '#486174', main = '#134f89'

// Drawing primitives and gradients. The two aircraft share one palette.
let body='', defs=''
function grad(n,list,x=0,y=0,X=1,Y=0){defs+='<linearGradient id="'+n+'" x1="'+x+'" y1="'+y+'" x2="'+X+'" y2="'+Y+'">'+list.map(([u,c])=>'<stop offset="'+u+'" stop-color="'+c+'"/>').join('')+'</linearGradient>\n'}
grad('chord',[[0,'#afc4d2'],[.09,'#e5eef3'],[.24,'#fff'],[.65,'#dbe7f0'],[1,'#b8ccdc']],0,0,.18,.86)
grad('port',[[0,'#a1b6c9'],[.15,'#cadbe7'],[.63,'#f4f9fc'],[.94,'#f7fbfe'],[1,'#9ab0c1']],.15,0,0,1)
grad('hull',[[0,'#c9dbe6'],[.08,'#e8f0f6'],[.30,'#fcfefe'],[.52,'#dfebf4'],[.75,'#bfd2e1'],[.93,'#9baec1'],[1,'#758fa6']])
grad('fin',[[0,'#e9f2f8'],[.34,'#fafdff'],[.90,'#b1c4d2'],[1,'#96b1c5']],.01,.25,.91,.68)
grad('glass',[[0,'#273c54'],[.28,'#436780'],[.51,'#7191a4'],[.63,'#47637b'],[1,'#1b334b']],0,0,.6,.91)
grad('pod',[[0,'#1b4190'],[.14,'#6ca6d2'],[.31,'#ecf8ff'],[.42,'#96c2e3'],[.67,'#3586bd'],[.9,'#1d5384'],[1,'#184075']])
grad('hub',[[0,'#b0d9ff'],[.34,'#508ec7'],[.82,'#154377'],[1,'#082c58']],.05,0,.58,.95)

function group(m,more=''){body+='<g transform="'+m+'" '+more+'>'}
function end(){body+='</g>\n'}
function path(d,f='none',s=edge,w=.024,more=''){body+='<path d="'+d+'" fill="'+f+'" stroke="'+s+'" stroke-width="'+w+'" '+more+'/>'}
const fill=n=>'url(#'+n+')'
function oval(x,y,rx,ry,f,s,w,more=''){body+='<ellipse cx="'+x+'" cy="'+y+'" rx="'+rx+'" ry="'+ry+'" stroke="'+s+'" stroke-width="'+w+'" fill="'+f+'" '+more+'/>'}
function poly(a,f,s=edge,w=.026,more=''){path('M'+a.map(pt).join('L')+'Z',f,s,w,more)}
function txt(x,y,s,size=21,anchor='middle',weight=400,color=ink){body+='<text x="'+x+'" y="'+y+'" font-family="Liberation Sans,Arial,sans-serif" font-size="'+size+'" font-weight="'+weight+'" text-anchor="'+anchor+'" fill="'+color+'">'+s+'</text>'}

// X selects the kinked X-57 wing. t is the side of the aircraft (-1 or 1).
function wing(X, t, tail = false) {
  const sign = t, half = tail ? 1.82 : 6.05, z0 = tail ? .10 : .49
  function point(u, k) {
    const x = u * half
    const z = z0 + (tail ? .024 : .039) * x
    const cr = tail ? .96 : X ? 1.38 : 1.58
    const taper = tail ? .60 : X ? .50 : .56
    const off = X && !tail
        ? (u <= .5438 ? .42 / .5438 * u : .42 + .58 * (u - .5438) / .4562)
        : u
    const c = cr * (1 - (1 - taper) * off)
    const q = (tail ? 4.45 : 0) + x * (tail ? .105 : X ? .036 : .01)
    return [x * sign, q + (k - .25) * c, z]
  }
  const wingPoints=(u,k,v,h)=> [point(u,k),point(v,k),point(v,h),point(u,h)]
  let base=tail ? .01:.066, q=[[base,0],[.5438,0],[.96,0],[.99,.024],[1,.09],[1,.88],[.995,.99],[.98,1],[.5438,1],[base,1]].map(q=>point(...q))
  let thickness=tail ? .037:.077
  poly([...q.slice(0,6),...q.slice(0,6).reverse().map(([x,y,z])=>[x,y,z-thickness])],'#8da8bc',edge,.02)
  poly(q,fill(t===1?'chord':'port'))
  path('M'+[[base,.07],[.5438,.07],[.965,.07]].map(q=>pt(point(...q))).join('L'),'none','#ffffff',.027)
  path('M'+[[base,.16],[.5438,.16],[.944,.16]].map(q=>pt(point(...q))).join('L'),'none','#839cac',.012)
  if (!tail){
    poly([point(.121,.745),point(.5438,.745),point(.745,.745),point(.745,.98),point(.5438,.98),point(.121,.98)],'#c7d7e3','#627b91',.017)
    poly(wingPoints(.755,.753,.96,.97),'#d9e6ee','#657f93',.017)
    for(let u of [.18,.34,.51,.70,.82,.944])path(line(point(u,.749),point(u,.81)),'none','#627b91',.028)
    if(X)path(line(point(.5438,.16),point(.5438,.74)),'none','#819daf',.013)
  }else poly(wingPoints(.082,.682,.945,.965),'#c8dbe8','#628297',.018)
}

function hull(X){const l=X ? .97:.94
  group('rotate('+r(ang)+') scale('+(l*.938)+' '+l+')')
  path('M-.03 -3.63 Q-.1 -3.63 -.113 -3.36 C-.16 -2.77 -.4 -1.9 -.53 -1.18 C-.62 -.69 -.633 .35 -.59 .91 Q-.56 1.53 -.355 1.945 Q-.213 2.207 0 2.22 Q.21 2.205 .355 1.927 Q.583 1.45 .60 .787 Q.65 -.52 .516 -1.27 C.368 -1.978 .155 -3.01 .112 -3.42 Q.10 -3.63 -.03 -3.63Z',fill('hull'),edge,.029)
  path('M.021 -3.43 C.115 -2.24 .43 -1.21 .462 -.12 Q.51 1.678 .067 2.16 Q.58 1.94 .584 .64 Q.64 -.69 .411 -1.615 Q.18 -2.65 .10 -3.45Z','#536f89','none',0,'fill-opacity=".22"')
  path('M-.36 .74 Q-.41 1.40 -.19 1.94 Q-.462 1.64 -.47 .94Z','#fff','none',0,'fill-opacity=".75"')
  path('M.37 -.58 C.5 -.267 .53 .4 .442 1.01 L.548 1.13 Q.632 .415 .541 -.55Z','#52748c',edge,.018)
  path('M.435 .204 L.575 .281 M.473 .21 L.60 .27 M.447 -.121 L.576 -.096','none','#e7f1f8',.033)
  path('M-.565 .54 Q-.54 .29 -.43 .246 Q-.13 .135 .254 .19 Q.426 .245 .475 .528 L.485 .799 Q.079 1.025 -.536 .79Z',fill('glass'),'#263f5b',.023)
  path('M-.081 .189 L-.13 .913 M.33 .234 L.374 .84 M-.472 .295 L-.51 .764','none','#dde9f3',.039)
  path('M-.444 1.18 Q.02 1.391 .529 1.163 M.367 1.228 Q.406 1.736 .25 1.961 M.496 .834 Q.55 1.098 .47 1.454','none','#7492a9',.014)
  path('M-.22 1.884 Q0 1.937 .242 1.85','none','#9eb4c5',.014)
  end()
}

function airframe(X){
  wing(X,-1,true);wing(X,1,true)
  hull(X)
  poly([[0,3.18,.21],[0,3.96,.53],[0,4.895,1.80],[0,5.1,1.83],[0,5.46,1.79],[0,5.22,.31],[0,4.92,.1]],fill('fin'),edge,.026)
  path(line([0,5.28,1.78],[0,4.91,.38]),'none','#66859b',.014)
  path(line([0,4.92,1.735],[0,5.39,1.7]),'none','#819cad',.048)
  poly([[-.59,-.254,.488],[.56,-.254,.488],[.56,1.012,.488],[-.59,1.012,.488]],fill('hull'),'none',0); wing(X,-1);wing(X,1)
  poly([[-.43,-.327,.49],[.43,-.327,.49],[.43,1.017,.49],[-.41,1.017,.49]],fill('hull'),'none',0)
    path(line([-.426,1.01,.49],[.43,1.01,.49]),'none','#879eae',.018);for(let t of [-1,1])path(line([t*.432,-.33,.493],[t*.432,.94,.493]),'none','#879eae',.014)
  path(line([-.445,-.345,.47],[.445,-.345,.47]),'none','#7b93a5',.018)
}

// Illustrative propeller groups. A count includes both wings.
// Smaller high-lift propellers use the same blue as the main propellers.
const figures = {
  6: [
    { label: '(a) Conventional twin', kind: 'inboard', count: 2 },
    { label: '(b) Wingtip twin', kind: 'tip', count: 2 },
    { label: '(c) Distributed propulsion', kind: 'distributed', count: 6 },
  ],
  7: [
    { label: '(a) Wingtip propulsion', kind: 'tip', count: 2 },
    { label: '(b) Distributed propulsion', kind: 'distributed', count: 8 },
    { label: '(c) Wingtip and high-lift propellers', kind: 'tip', count: 2, highLift: 8 },
  ],
}

function layout(X, { kind, count, highLift = 0 }) {
  const h = 12.1 / 2
  const diameter = (X ? 1.72 : 1.65) * Math.sqrt(2 / count)
  const rows = []
  function pair(x, diam, auxiliary = false) {
    const u = x / h
    const leading = -.25 * (X ? 1.38 : 1.58) * (1 - u * (X ? .5 : .44)) + x * (X ? .036 : .01)
    const y = leading - (auxiliary ? .394 : kind === 'distributed' ? .55 : .73)
    for (const side of [-1, 1]) {
      rows.push({ loc: [side * x, y, .41 + .039 * x], diam, auxiliary })
    }
  }
  if (kind === 'tip') pair(h, diameter)
  if (kind === 'inboard') pair(.35 * h, diameter)
  if (kind === 'distributed') {
    for (let i = 0; i < count / 2; i++) {
      const x = X
        ? .65 + diameter / 2 + i / (count / 2 - 1) * .76 * (h - .70 - diameter)
        : .7 + (i + .5) * .865 * (h - .7) / (count / 2)
      pair(x, diameter)
    }
  }
  const small = .62
  for (let i = 0; i < highLift / 2; i++) {
    const x = .65 + small / 2 + i / (highLift / 2 - 1) * .94 * (h - .70 - diameter / 2 - small)
    pair(x, small, true)
  }
  return rows.sort((a, b) => a.loc[0] - b.loc[0])
}

function prop({ loc, diam, auxiliary }) {
  const [a, b] = p(loc), R = diam / 2, rr = .185 * Math.pow(diam / 1.72, .57)
  group('translate(' + a + ' ' + b + ')', 'class="' + (auxiliary ? 'high-lift' : 'main') + '"')
  group('rotate(' + r(ang) + ') scale(' + rr + ')')
  path('M-.90 .07 C-1.02 -1.38 -.94 -2.36 -.81 -3.22 C-.6 -4.558 -.22 -5.57 0 -5.63 C.21 -5.61 .8 -3.57 .88 -2.88 Q1 -1.83 .88 .115 Z', fill('pod'), '#224a6f', .020 / rr)
  path('M-.903 -1.64 Q0 -1.09 .92 -1.65', 'none', '#f1f8ff', .078)
  path('M-.748 -3.32 Q.035 -2.98 .788 -3.31', 'none', '#366A96', .064)
  end()
  group('matrix(' + [r(ca * R), r(sa * se * R), 0, r(ce * R), 0, 0].join(' ') + ')')
  oval(0, 0, 1, 1, '#277bba', main, .016 / R, 'fill-opacity=".098" stroke-opacity=".62"')
  const n = auxiliary ? 5 : 3
  for (let i = 0; i < n; i++) {
    group('rotate(' + (360 * i / n + 23) + ')')
    path('M-.034 -.056 Q-.108 -.36 -.079 -.585 Q-.049 -.864 .008 -.969 Q.037 -.991 .064 -.948 C.058 -.706 .058 -.52 .063 -.42 Q.075 -.317 .043 -.08Z', main, main, .013)
    path('M-.022 -.85 Q.031 -.869 .061 -.843', 'none', '#ceeaff', .035)
    end()
  }
  end()
  oval(0, 0, rr * .83, rr * .81, fill('hub'), '#174771', .022)
  oval(-rr * .16, rr * .12, rr * .31, rr * .32, '#bddff8', main, .014)
  end()
}

function render(number) {
  const X = number === 7, w = 1560, h = 319
  body = ''
  figures[number].forEach((panel, i) => {
    const x = 260 + 520 * i
    group('translate(' + (x + 5) + ' 189) scale(36)', 'id="layout-' + (i + 1) + '"')
    airframe(X)
    layout(X, panel).forEach(prop)
    end()
    txt(x, 297, panel.label, 25.5, 'middle', 500)
  })
  const base = join(out, 'Fig' + number)
  const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="180mm" height="' + r(h * 180 / w) +
    'mm" viewBox="0 0 ' + w + ' ' + h + '"><defs>' + defs +
    '</defs><g stroke-linejoin="round" stroke-linecap="round"><rect x="0" y="0" width="' +
    w + '" height="' + h + '" fill="white"/>' + body + '</g></svg>\n'
  fs.writeFileSync(base + '.svg', svg)
  if (png) execFileSync('inkscape', [base + '.svg', '--export-dpi=600', '--export-filename=' + base + '.png'])
}

for (const number of [6, 7]) {
  if (only === 'both' || only === String(number)) render(number)
}
