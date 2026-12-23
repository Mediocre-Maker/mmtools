// PNG rasterization via @resvg/resvg-js (MPL-2.0, zero GPL/LGPL/AGPL dependencies).
import { Resvg } from '@resvg/resvg-js';
import { getBundledFontFiles } from './node-glyphs.js';

export interface RasterResult {
  png: Buffer;
  width: number;
  height: number;
}

export function renderSvgToPng(
  svg: string,
  options: { width: number; bgHex?: string },
): RasterResult {
  const resvg = new Resvg(svg, {
    fitTo: { mode: 'width', value: options.width },
    ...(options.bgHex ? { background: options.bgHex } : {}),
    font: {
      fontFiles: getBundledFontFiles(),
      loadSystemFonts: false,
    },
    logLevel: 'off',
  });
  const rendered = resvg.render();
  return {
    png: rendered.asPng(),
    width: rendered.width,
    height: rendered.height,
  };
}
