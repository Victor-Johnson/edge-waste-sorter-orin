import { useEffect, useMemo, useRef, useState } from 'react';
import data from './data/items.json';
import study from './data/study.json';
import { plain } from './names';

type Item = { is: string; sure: number; said?: string; looks?: string };
const items: Item[] = (data.items as (number | string)[][]).map(([is, sure, said, looks]) => ({
  is: data.materials[is as number], sure: sure === undefined ? -1 : sure as number,
  said: said === undefined ? undefined : data.materials[said as number], looks: looks as string | undefined,
}));
const SOURCE = 56;
const start = study.curve.findIndex((p) => p.t === study.chosen);
const mistake = items.findIndex((i) => i.said && i.said !== i.is);
const closest = items.findIndex((i) => i.sure < study.chosen);
const unseen = items.findIndex((i) => i.sure < 0 && i.is === 'metal');
const seen = study.labelled - study.missed;
const percent = (v: number) => `${Math.round(v * 100)}%`;

function describe(item: Item, t: number) {
  if (!item.said) return ['Never noticed', `This is ${item.is}. The model didn't detect it at all, so it wouldn't ask a person either.`];
  const looks = `The model thought it was ${plain(item.looks!)}, and was ${(Math.floor(item.sure * 1000) / 10).toFixed(1)}% sure.`;
  if (item.sure < t) {
    return ['Handed to a person', `This is ${item.is}. ${looks} ${item.said === item.is
      ? 'It was right, but not sure enough to go ahead.' : `Sorting it as ${item.said} would have been a mistake.`}`];
  }
  return item.said === item.is ? [`Sorted as ${item.said}, correctly`, looks]
    : [`Sorted as ${item.said}, wrongly`, `This is ${item.is}. ${looks}`];
}

export function Wall({ children }: { children: React.ReactNode }) {
  const [index, setIndex] = useState(start);
  const [picked, setPicked] = useState(mistake);
  const [width, setWidth] = useState(0);
  const [sheet, setSheet] = useState<HTMLImageElement | null>(null);
  const frame = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const point = study.curve[index];
  const sorted = point.correct + point.wrong;

  useEffect(() => {
    const watch = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    watch.observe(frame.current!);
    const image = new Image();
    image.onload = () => setSheet(image);
    image.src = '/items/sheet.webp';
    return () => watch.disconnect();
  }, []);

  // Wide screens fill column by column, so the threshold is a vertical line. Phones fill row by row.
  const wide = width > 700;
  const layout = useMemo(() => {
    const rows = wide ? Math.round(Math.sqrt((430 * items.length) / width)) : Math.ceil(items.length / 20);
    const columns = wide ? Math.ceil(items.length / rows) : 20;
    return { rows, columns, size: width / columns };
  }, [wide, width]);
  const { rows, columns, size } = layout;
  const place = (i: number) => (wide ? [Math.floor(i / rows), i % rows] : [i % columns, Math.floor(i / columns)]);

  useEffect(() => {
    if (!width || !canvas.current) return;
    const ratio = Math.min(2, devicePixelRatio || 1);
    const board = canvas.current;
    board.width = Math.round(width * ratio);
    board.height = Math.round(rows * size * ratio);
    const pen = board.getContext('2d')!;
    pen.scale(ratio, ratio);
    const snap = (v: number) => Math.round(v * ratio) / ratio;
    items.forEach((item, i) => {
      const [c, r] = place(i);
      const x = snap(c * size), y = snap(r * size), w = snap((c + 1) * size) - x, h = snap((r + 1) * size) - y;
      if (sheet) {
        pen.drawImage(sheet, (i % data.columns) * SOURCE, Math.floor(i / data.columns) * SOURCE, SOURCE, SOURCE,
          x, y, w, h);
      } else { pen.fillStyle = '#4b5568'; pen.fillRect(x, y, w, h); }
      if (item.sure < point.t) {
        pen.fillStyle = item.said ? 'rgba(255,255,255,.58)' : 'rgba(255,255,255,.86)';
        pen.fillRect(x, y, w, h);
      }
    });
    const outline = (i: number, colour: string, line: number) => {
      const [c, r] = place(i);
      pen.strokeStyle = colour; pen.lineWidth = line;
      pen.strokeRect(c * size + line / 2, r * size + line / 2, size - line, size - line);
    };
    items.forEach((item, i) => { if (item.said && item.said !== item.is && item.sure >= point.t) outline(i, '#e3170a', Math.max(3, size / 8)); });
    const [c, r] = place(picked);
    pen.strokeStyle = '#111'; pen.lineWidth = 2; pen.strokeRect(c * size - 1, r * size - 1, size + 2, size + 2);
  }, [sheet, width, layout, point, picked]);

  const locate = (e: React.PointerEvent) => {
    const box = frame.current!.getBoundingClientRect();
    const c = Math.floor((e.clientX - box.left) / size), r = Math.floor((e.clientY - box.top) / size);
    return Math.max(0, Math.min(items.length - 1, wide ? c * rows + r : r * columns + c));
  };
  const inspect = (e: React.PointerEvent) => setPicked(locate(e));
  const drag = (e: React.PointerEvent) => {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
    const box = frame.current!.getBoundingClientRect();
    const share = ((e.clientX - box.left) / box.width) * columns * rows / items.length;
    let best = 0;
    study.curve.forEach((p, i) => { if (Math.abs(p.coverage - share) < Math.abs(study.curve[best].coverage - share)) best = i; });
    setIndex(best);
  };
  const keys = (e: React.KeyboardEvent) => {
    const step = { ArrowRight: -1, ArrowUp: -1, ArrowLeft: 1, ArrowDown: 1, PageUp: -10, PageDown: 10 }[e.key];
    if (!step) return;
    e.preventDefault();
    setIndex(Math.max(0, Math.min(study.curve.length - 1, index + step)));
  };
  const line = Math.ceil(sorted / rows) * size;
  const [verdict, detail] = describe(items[picked], point.t);
  const summary = `At ${percent(point.t)} sure: ${sorted} sorted by itself, ${point.wrong} wrong, ${seen - sorted} handed to a person, ${study.missed} never noticed.`;

  return (
    <section className="wall-section">
      <div className="top">
        <h1>Of {study.labelled} pieces of waste, this AI would sort <b>{sorted}</b> by itself
          and get <b className={point.wrong ? 'bad' : ''}>{point.wrong || 'none'}</b> wrong.</h1>
        <div className="intro">{children}</div>
      </div>

      <div className="sure">
        <label htmlFor="sure">The AI sorts an item by itself only when it's at least <output>{percent(point.t)}</output> sure. That's its confidence threshold.{wide && ' Drag the line to change that.'}</label>
        {!wide && <input id="sure" type="range" min={0} max={study.curve.length - 1} value={study.curve.length - 1 - index}
          aria-valuetext={summary} onChange={(e) => setIndex(study.curve.length - 1 - Number(e.target.value))} />}
        <button type="button" className="quiet" onClick={() => setIndex(start)} disabled={index === start}>
          Back to {percent(study.chosen)}</button>
      </div>

      <div className="regions" style={{ gridTemplateColumns: wide
        ? `minmax(150px, ${sorted}fr) minmax(170px, ${seen - sorted}fr) minmax(150px, ${study.missed}fr)` : undefined }}>
        <p><b>{sorted}</b> sorted by itself</p><p><b>{seen - sorted}</b> handed to a person</p>
        <p><b>{study.missed}</b> never noticed</p>
      </div>
      <div className="wall" ref={frame} style={{ height: rows * size || 430 }}>
        <canvas ref={canvas} role="img" aria-label={`Photos of all ${study.labelled} test items, most certain first. ${summary}`}
          onPointerDown={inspect} onPointerMove={(e) => { if (e.pointerType === 'mouse') inspect(e); }} />
        {wide && <div className="handle" style={{ left: line }} role="slider" tabIndex={0}
          aria-label="How sure it must be to sort an item by itself" aria-valuemin={10} aria-valuemax={95}
          aria-valuenow={Math.round(point.t * 100)} aria-valuetext={summary} onKeyDown={keys}
          onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)} onPointerMove={drag}><span>{percent(point.t)} sure</span></div>}
      </div>

      <div className="under">
        <figure className="item">
          <img src={`/items/${picked}.webp`} width={260} height={260} alt="" />
          <figcaption>
            <strong className={verdict.endsWith('wrongly') ? 'bad' : ''}>{verdict}</strong>
            <span>{detail}</span>
            <span className="jumps">
              <button type="button" onClick={() => { setIndex(start); setPicked(mistake); }}>The mistake</button>
              <button type="button" onClick={() => { setIndex(start); setPicked(closest); }}>The closest call</button>
              <button type="button" onClick={() => { setIndex(start); setPicked(unseen); }}>A can it never saw</button>
            </span>
          </figcaption>
        </figure>
        <p>Every square is a real item from {study.images.heldout} test photos, lined up from the model's highest confidence to its
          lowest.{wide ? ' Point at' : ' Tap'} any of them to see what it thought. Raise the threshold and it sorts fewer items, so
          people have more to check. The palest squares are the bigger problem. They are missed detections: the
          model never saw them, so no threshold brings them back.</p>
      </div>
    </section>
  );
}
