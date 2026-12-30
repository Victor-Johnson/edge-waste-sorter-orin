import { useEffect, useRef, useState } from 'react';
import study from './data/study.json';

const H = 340, L = 44, R = 16, T = 30, B = 44;
const MAX_X = 0.8, MAX_Y = 0.06;

export function RiskCurve() {
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(680);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(box.current!);
    return () => observer.disconnect();
  }, []);
  const x = (v: number) => L + (v / MAX_X) * (width - L - R);
  const y = (v: number) => H - B - (v / MAX_Y) * (H - T - B);
  const points = study.curve;
  const line = points.map((p) => `${x(p.coverage)},${y(p.rate)}`).join(' ');
  const band = [...points.map((p) => `${x(p.coverage)},${y(p.ci[1])}`),
    ...[...points].reverse().map((p) => `${x(p.coverage)},${y(p.ci[0])}`)].join(' ');
  const now = points.find((p) => p.t === study.chosen)!;
  return (
    <figure className="wide" ref={box}>
      <svg width={width} height={H} role="img"
        aria-label="The more items the AI sorts by itself, the more it gets wrong. The same values are in the table below.">
        <text x={0} y={14} className="axis">Error rate, share of sorted items it got wrong</text>
        {[0, 0.02, 0.04, 0.06].map((v) => (
          <g key={v}><line x1={L} x2={width - R} y1={y(v)} y2={y(v)} className="grid" />
            <text x={L - 8} y={y(v) + 4} textAnchor="end" className="axis">{v * 100}%</text></g>
        ))}
        {[0, 0.2, 0.4, 0.6, 0.8].map((v) => (
          <text key={v} x={x(v)} y={H - B + 20} textAnchor="middle" className="axis">{Math.round(v * 100)}%</text>
        ))}
        <text x={width - R} y={H - 4} textAnchor="end" className="axis">Share of all items it sorts by itself</text>
        <polygon points={band} className="band" />
        <line x1={L} x2={width - R} y1={y(study.target)} y2={y(study.target)} className="target" />
        <text x={L + 6} y={y(study.target) - 6} className="axis">My target</text>
        <polyline points={line} className="curve" />
        <line x1={x(now.coverage)} x2={x(now.coverage)} y1={T} y2={H - B} className="cross" />
        <circle cx={x(now.coverage)} cy={y(now.rate)} r={6} className="here" />
        <text x={x(now.coverage) + 8} y={T + 12} className="value">
          {Math.round(now.t * 100)}% sure
        </text>
      </svg>
      <figcaption>
        Further right, it sorts more by itself and tends to get more wrong. The shaded area is the 95%
        confidence interval, or how far luck could move the line.
      </figcaption>
      <details>
        <summary>Show the numbers</summary>
        <table>
          <thead><tr><th>How sure</th><th>Sorted</th><th>Wrong</th><th>Rate (95% interval)</th></tr></thead>
          <tbody>
            {points.filter((p) => Math.round(p.t * 100) % 10 === 0 || p.t === study.chosen).map((p) => (
              <tr key={p.t}><td>{Math.round(p.t * 100)}%</td><td>{p.correct + p.wrong}</td><td>{p.wrong}</td>
                <td>{(p.rate * 100).toFixed(1)}% ({(p.ci[0] * 100).toFixed(1)} to {(p.ci[1] * 100).toFixed(1)})</td></tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
