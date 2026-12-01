import type { CallRow, Coefficient } from "./types";

const pct = new Intl.NumberFormat("en-US", { style: "percent", maximumFractionDigits: 1 });
const num = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });

function scale(value: number, min: number, max: number, a: number, b: number) {
  return a + ((value - min) / (max - min || 1)) * (b - a);
}

export function ScatterPlot({ rows, slope, intercept }: { rows: CallRow[]; slope: number; intercept: number }) {
  const width = 900, height = 430, left = 72, right = 26, top = 24, bottom = 62;
  const xs = rows.map(r => r.hedge_rate_per_1k), ys = rows.map(r => r.drawdown_5d);
  const xMin = Math.min(...xs), xMax = Math.max(...xs), yMin = Math.min(...ys, -0.01), yMax = Math.max(...ys, 0.01);
  const x = (v: number) => scale(v, xMin, xMax, left, width - right);
  const y = (v: number) => scale(v, yMin, yMax, height - bottom, top);
  return <div className="chart-wrap">
    <svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-labelledby="scatter-title scatter-desc">
      <title id="scatter-title">Hedge language and five-session drawdown</title>
      <desc id="scatter-desc">Each point is an earnings call. The model line is nearly flat relative to dispersion.</desc>
      {[0, .25, .5, .75, 1].map(t => { const v=yMin+t*(yMax-yMin); return <g key={t}><line x1={left} x2={width-right} y1={y(v)} y2={y(v)} className="grid"/><text x={left-12} y={y(v)+4} textAnchor="end">{pct.format(v)}</text></g>; })}
      <line x1={left} x2={width-right} y1={y(0)} y2={y(0)} className="zero" />
      <line x1={x(xMin)} x2={x(xMax)} y1={y(intercept+slope*xMin)} y2={y(intercept+slope*xMax)} className="estimate" />
      {rows.map((r,i) => <circle key={`${r.ticker}-${r.date}-${i}`} cx={x(r.hedge_rate_per_1k)} cy={y(r.drawdown_5d)} r="4" className="point" tabIndex={0}><title>{r.ticker} · {r.date} · hedge {num.format(r.hedge_rate_per_1k)} · drawdown {pct.format(r.drawdown_5d)}</title></circle>)}
      <text x={(left+width-right)/2} y={height-15} textAnchor="middle" className="axis-label">Hedge terms per 1,000 words</text>
      <text transform={`translate(18 ${(top+height-bottom)/2}) rotate(-90)`} textAnchor="middle" className="axis-label">Worst return over five sessions</text>
    </svg>
  </div>;
}

export function CoefficientPlot({ rows }: { rows: Coefficient[] }) {
  const width=900, height=Math.max(210, rows.length*54+70), left=310, right=35, top=30, bottom=35;
  const limit=Math.max(...rows.flatMap(r=>[Math.abs(r.ci_low),Math.abs(r.ci_high)]), .01);
  const x=(v:number)=>scale(v,-limit,limit,left,width-right);
  return <div className="chart-wrap"><svg className="chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Coefficient estimates with 95 percent confidence intervals">
    <line x1={x(0)} x2={x(0)} y1={top-12} y2={height-bottom} className="zero" />
    {rows.map((r,i)=>{const cy=top+i*54; return <g key={r.specification}><text x={left-16} y={cy+5} textAnchor="end">{r.specification}</text><line x1={x(r.ci_low)} x2={x(r.ci_high)} y1={cy} y2={cy} className="ci"/><circle cx={x(r.coefficient)} cy={cy} r="6" className="coef"><title>{pct.format(r.coefficient)}, 95% CI {pct.format(r.ci_low)} to {pct.format(r.ci_high)}, p {r.p_value_hc3.toFixed(3)}</title></circle></g>})}
    <text x={left} y={height-8}>{pct.format(-limit)}</text><text x={x(0)} y={height-8} textAnchor="middle">0%</text><text x={width-right} y={height-8} textAnchor="end">{pct.format(limit)}</text>
  </svg></div>;
}

export function MiniBars({ values }: { values: Array<{label:string; value:number}> }) {
  const max=Math.max(...values.map(v=>v.value),1);
  return <div className="mini-bars" role="img" aria-label="Section signal rates">{values.map(v=><div className="bar-row" key={v.label}><span>{v.label}</span><div className="bar-track"><span style={{width:`${100*v.value/max}%`}} /></div><strong>{num.format(v.value)}</strong></div>)}</div>;
}

export function Histogram({ rows }: { rows: CallRow[] }) {
  const width=430,height=260,left=48,right=18,top=18,bottom=44,bins=10;
  const values=rows.map(r=>r.hedge_rate_per_1k), min=Math.min(...values), max=Math.max(...values);
  const counts=Array.from({length:bins},()=>0);
  values.forEach(v=>counts[Math.min(bins-1,Math.floor(((v-min)/(max-min||1))*bins))]++);
  const peak=Math.max(...counts,1), barWidth=(width-left-right)/bins;
  return <div className="chart-wrap"><svg className="chart small-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Distribution of hedge terms per 1,000 words">
    {counts.map((count,i)=><rect key={i} x={left+i*barWidth+2} y={scale(count,0,peak,height-bottom,top)} width={barWidth-4} height={height-bottom-scale(count,0,peak,height-bottom,top)} className="hist-bar"><title>{count} calls</title></rect>)}
    <line x1={left} x2={width-right} y1={height-bottom} y2={height-bottom} className="zero"/><text x={left} y={height-15}>{num.format(min)}</text><text x={width-right} y={height-15} textAnchor="end">{num.format(max)}</text><text x={width/2} y={height-8} textAnchor="middle" className="axis-label">Hedge terms / 1,000</text>
  </svg></div>;
}

export function ReturnComparison({ rows }: { rows: CallRow[] }) {
  const width=430,height=260,left=52,right=18,top=18,bottom=48;
  const all=rows.flatMap(r=>[r.return_5d,r.abnormal_return_5d]), min=Math.min(...all), max=Math.max(...all);
  const x=(v:number)=>scale(v,min,max,left,width-right), y=(v:number)=>scale(v,min,max,height-bottom,top);
  return <div className="chart-wrap"><svg className="chart small-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Absolute return compared with return relative to SPY">
    <line x1={x(min)} y1={y(min)} x2={x(max)} y2={y(max)} className="diagonal"/>
    {rows.map((r,i)=><circle key={i} cx={x(r.return_5d)} cy={y(r.abnormal_return_5d)} r="2.5" className="point"><title>{r.ticker} {r.date}: absolute {pct.format(r.return_5d)}, vs SPY {pct.format(r.abnormal_return_5d)}</title></circle>)}
    <text x={width/2} y={height-8} textAnchor="middle" className="axis-label">Absolute five-session return</text><text transform={`translate(14 ${height/2}) rotate(-90)`} textAnchor="middle" className="axis-label">Return vs SPY</text>
  </svg></div>;
}
