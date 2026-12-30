import { Belt } from './Belt';
import { Compare } from './Compare';
import { End, Risk, Timing } from './Notes';
import { Wall } from './Wall';

const detector = import.meta.env.VITE_DETECTOR === 'on';

export function App() {
  return (
    <>
      <header><a href="https://victorjohnson.dev">Victor Johnson</a>
        <nav>{detector && <a href="#belt">Try it</a>}<a href="https://github.com/Victor-Johnson/edge-waste-sorter-orin">Code</a></nav></header>
      <main>
        <Wall>
          <p>I put a waste-detection model (YOLO26m) on a Jetson Orin Nano, a computer small enough to sit beside a
            recycling belt. It says what each item is made of and how confident it is. I built the part that
            decides when to trust it and when to ask a person.</p>
        </Wall>
        <Belt detector={detector} />
        <Risk />
        <Timing />
        <Compare />
        <End />
      </main>
    </>
  );
}
