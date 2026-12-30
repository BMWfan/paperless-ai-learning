import { describe, expect, it } from 'vitest';
import { renderPages, type RenderedPage } from '../../src/server/ocr/render.js';

function syntheticPdf() {
  const box = '0 g 8 8 32 32 re f\n';
  const page = (w: number, h: number, stream: number) => `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${w} ${h}] /Resources << >> /Contents ${stream} 0 R >>`;
  const stream = `<< /Length ${Buffer.byteLength(box)} >>\nstream\n${box}endstream`;
  const entries = [
    '<< /Type /Catalog /Pages 2 0 R >>',
    '<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>',
    page(72, 144, 4), stream, page(144, 72, 6), stream,
  ];
  let pdf = '%PDF-1.4\n';
  const offsets = [0];
  for (const [i, obj] of entries.entries()) {
    offsets.push(Buffer.byteLength(pdf));
    pdf += `${i + 1} 0 obj\n${obj}\nendobj\n`;
  }
  const xref = Buffer.byteLength(pdf);
  pdf += `xref\n0 ${offsets.length}\n0000000000 65535 f \n` + offsets.slice(1).map((x) => `${String(x).padStart(10, '0')} 00000 n \n`).join('') + `trailer\n<< /Size ${offsets.length} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
  return Buffer.from(pdf);
}

describe('real PDFium renderer (offline synthetic documents)', () => {
  it('renders two pages, limits size/pages, and can render again after early iterator return', async () => {
    const pdf = syntheticPdf();
    const bounded: RenderedPage[] = [];
    for await (const p of renderPages(pdf, { dpi: 144, maxPages: 1, maxSide: 100 })) bounded.push(p);
    expect(bounded).toHaveLength(1);
    const first = bounded[0]!;
    expect(first.total).toBe(2);
    expect(first.index).toBe(0);
    expect(Math.max(first.image.width, first.image.height)).toBe(100);
    expect(first.image.data.length).toBe(first.image.width * first.image.height * 3);
    expect(first.image.data.some((x) => x < 128)).toBe(true);
    expect(first.image.data.some((x) => x > 240)).toBe(true);
    for await (const p of renderPages(pdf, { dpi: 72, maxPages: 0 })) {
      expect(p.index).toBe(0);
      break;
    }
    const pages: RenderedPage[] = [];
    for await (const p of renderPages(pdf, { dpi: 72, maxPages: 0 })) pages.push(p);
    expect(pages.map((p) => [p.index, p.total, p.image.width, p.image.height])).toEqual([[0, 2, 72, 144], [1, 2, 144, 72]]);
  });

  it('rejects a malformed PDF without an external model', async () => {
    const pages = renderPages(Buffer.from('%PDF-invalid'), { dpi: 72, maxPages: 1 });
    await expect(pages.next()).rejects.toThrow('The PDF cannot be opened');
  });
});
