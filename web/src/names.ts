const words: Record<string, string> = { transp: 'clear', transparent: 'clear', blue5l: 'large blue',
  multicolor: 'multicoloured', multicolorv: 'multicoloured', color: 'coloured' };

/** Turn a dataset class such as "bottle-transp-full" into words. */
export function plain(name: string) {
  if (name === 'cans') return 'a can';
  if (name === 'canister') return 'a canister';
  const [kind, type, full] = name.split('-');
  if (type === 'cardboard') return `a ${kind} carton`;
  if (name === 'detergent-box') return 'a detergent box';
  const noun = { bottle: 'bottle', detergent: 'detergent bottle', glass: 'glass bottle' }[kind] ?? kind;
  const look = words[type] ?? type;
  return `${full ? 'an uncrushed' : /^[aeiou]/.test(look) ? 'an' : 'a'} ${look} ${noun}`;
}
