import { Belt } from './Belt';
import { End, Risk, Timing } from './Notes';
import { Wall } from './Wall';

const detector = import.meta.env.VITE_DETECTOR === 'on';

export function App() {
  return (
    <>
      <header><a href="https://victorjohnson.dev">Victor Johnson</a>
        <nav>{detector && <a href="#belt">Try the model</a>}<a href="https://github.com/Victor-Johnson/edge-waste-sorter-orin">Code</a></nav></header>
      <main>
        <Wall>
          <p>I got my team's waste detector running on a Jetson Orin Nano, a computer small enough to sit
            beside a recycling belt. Then I measured when it should decide, and when it should ask a person.</p>
        </Wall>
        <Belt detector={detector} />
        <Risk />
        <Timing />
        <End />
      </main>
    </>
  );
}
