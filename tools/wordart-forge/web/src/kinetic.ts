// Minimal pixel spark burst feedback for shuffle interactions (zero external dependencies).
const COLOURS = ['--mm-magenta-500', '--mm-mint-400', '--mm-cyan-400', '--mm-white'] as const;
let layer: HTMLDivElement | undefined;
let live = 0;

export function burstFrom(el: HTMLElement, count = 12, reach = 64): void {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  if (live > 48) return;
  if (!layer?.isConnected) {
    layer = document.createElement('div');
    layer.setAttribute('aria-hidden', 'true');
    layer.style.cssText = 'position:fixed;inset:0;pointer-events:none;overflow:clip;z-index:999;contain:strict';
    document.body.append(layer);
  }
  const r = el.getBoundingClientRect();
  const x = r.left + r.width / 2;
  const y = r.top + r.height / 2;
  const snap = (v: number) => Math.round(v / 4) * 4;
  for (let i = 0; i < count; i++) {
    const c = `var(${COLOURS[i % COLOURS.length]})`;
    const s = document.createElement('i');
    const plus = i % 3 === 0;
    s.style.cssText =
      `position:absolute;left:${snap(x)}px;top:${snap(y)}px;width:4px;height:4px;background:${c};` +
      (plus ? `box-shadow:4px 0 ${c},-4px 0 ${c},0 4px ${c},0 -4px ${c};` : '');
    const ang = (i / count) * Math.PI * 2 + Math.random() * 0.4;
    const d = reach * (0.6 + Math.random() * 0.5);
    const dx = Math.cos(ang) * d;
    const dy = Math.sin(ang) * d;
    layer.append(s);
    live++;
    s.animate(
      [
        { transform: 'translate(0,0)', opacity: 1 },
        { transform: `translate(${snap(dx)}px,${snap(dy)}px)`, opacity: 1, offset: 0.6 },
        { transform: `translate(${snap(dx * 1.1)}px,${snap(dy + 20)}px)`, opacity: 0 },
      ],
      { duration: 380, easing: 'steps(8, end)' },
    )
      .finished.catch(() => undefined)
      .then(() => {
        s.remove();
        live--;
      });
  }
}
