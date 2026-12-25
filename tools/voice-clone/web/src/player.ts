/** Plays one audio element at a time and reports progress to the waveforms. */
export class Player {
  tag: string | null = null;
  progress = 0;
  private el: HTMLAudioElement | null = null;
  private raf = 0;
  private readonly onChange: () => void;
  private readonly onFrame: () => void;

  constructor(onChange: () => void, onFrame: () => void) {
    this.onChange = onChange;
    this.onFrame = onFrame;
  }

  play(el: HTMLAudioElement, tag: string, onEnd?: () => void): void {
    this.stop();
    this.el = el;
    this.tag = tag;
    el.currentTime = 0;
    el.onended = () => {
      if (this.el === el) {
        this.stop();
        onEnd?.();
      }
    };
    void el.play().catch(() => {
      // Autoplay was refused or the clip failed; the play button simply returns to idle.
      if (this.el === el && this.tag === tag) {
        this.stop();
      }
    });
    const tick = () => {
      if (this.el !== el) {
        return;
      }
      this.progress = el.duration > 0 && Number.isFinite(el.duration) ? el.currentTime / el.duration : 0;
      this.onFrame();
      this.raf = requestAnimationFrame(tick);
    };
    this.onChange();
    tick();
  }

  stop(): void {
    cancelAnimationFrame(this.raf);
    const el = this.el;
    this.el = null;
    this.tag = null;
    this.progress = 0;
    if (el) {
      el.onended = null;
      el.pause();
    }
    this.onChange();
  }
}
