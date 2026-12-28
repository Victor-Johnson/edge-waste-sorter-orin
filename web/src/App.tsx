import { Belt } from './Belt';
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
          <p>My university team trained this AI to look at waste and say what each piece is made of. If it's sure,
            it would sort the item. If not, it asks a person. I got it running on a computer small enough to sit
            beside a recycling belt, then measured how sure is sure enough.</p>
        </Wall>
        <Belt detector={detector} />
        <Risk />
        <Timing />
        <End />
      </main>
    </>
  );
}
