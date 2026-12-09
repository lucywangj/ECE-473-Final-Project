// Charts: the search, her points by start time, and how late the set markets close.
(function () {
  const R = window.RGX;

  // ---- every setting the search tried ------------------------------------------------------------
  const logTicks = (lo, hi) => {
    const c = [];
    for (let e = Math.floor(Math.log10(lo)) - 1; e <= Math.ceil(Math.log10(hi)); e++) {
      for (const m of [1, 2, 5]) { const v = m * 10 ** e; if (v >= lo && v <= hi) c.push(v); }
    }
    if (c.length > 6) return c.filter((v) => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-9);
    if (c.length < 3) return d3.scaleLinear().domain([lo, hi]).ticks(4).filter((v) => v > 0);
    return c;
  };
  dash.draw('search', (el) => {
    const st = R.ready(el, 'tuning');
    if (!st) return;
    const rows = st[0].data.filter((r) => r.run === el.dataset.run).sort((a, b) => a.i - b.i);
    if (!rows.length) {
      const p = document.createElement('p');
      p.className = 'rgx-fail';
      p.textContent = 'No search on these matches in the data.';
      el.replaceChildren(p);
      return;
    }
    const kal = rows[0].brier_kalshi;
    const best = rows[rows.length - 1].best_so_far;
    const W = Math.max(260, el.clientWidth);
    const H = 254, mt = 18, mb = 44;
    const svg = R.svg(el, W, H, `${rows.length} settings tried; the best reached a Brier score of ${R.b3(best)}, against Kalshi's ${R.b3(kal)} on the same matches`);
    const lo = Math.min(d3.min(rows, (r) => r.brier_ours), kal) * 0.8;
    const hi = Math.max(d3.max(rows, (r) => r.brier_ours), kal) * 1.15;
    const y = d3.scaleLog([lo, hi], [H - mb, mt]);
    const yTicks = logTicks(lo, hi);
    const fmt = (v) => d3.format('~g')(+v.toPrecision(3));
    const ml = R.textWidth(svg, yTicks.map(fmt)) + 10;
    const x = d3.scaleLinear([0, Math.max(1, rows.length - 1)], [ml, W - 10]);
    svg.append('g').attr('class', 'rgx-grid').selectAll('line').data(yTicks).join('line')
      .attr('x1', ml).attr('x2', W - 10).attr('y1', (d) => y(d)).attr('y2', (d) => y(d));
    svg.append('g').selectAll('text').data(yTicks).join('text').attr('x', ml - 8).attr('y', (d) => y(d))
      .attr('dy', '0.32em').attr('text-anchor', 'end').text(fmt);
    const xt = x.ticks(Math.max(2, Math.floor((W - ml) / 80))).filter(Number.isInteger);
    svg.append('g').selectAll('text').data(xt).join('text').attr('x', (d) => x(d)).attr('y', H - mb + 16)
      .attr('text-anchor', 'middle').text((d) => d3.format(',d')(d));
    svg.append('text').attr('x', ml).attr('y', H - 6).text('Settings tried, in order');
    // stage starts
    let prev = null;
    for (const r of rows) {
      if (r.stage !== prev && r.stage !== 'blind') {
        svg.append('line').attr('class', 'rgx-ref').attr('x1', x(r.i)).attr('x2', x(r.i)).attr('y1', mt - 4).attr('y2', H - mb);
        svg.append('text').attr('x', x(r.i) + 4).attr('y', mt - 6).text(r.stage);
      }
      prev = r.stage;
    }
    svg.append('g').selectAll('circle').data(rows).join('circle').attr('cx', (r) => x(r.i)).attr('cy', (r) => y(r.brier_ours))
      .attr('r', 2.5).attr('fill', 'var(--rgx-muted)').attr('opacity', 0.75);
    svg.append('line').attr('x1', ml).attr('x2', W - 10).attr('y1', y(kal)).attr('y2', y(kal))
      .attr('stroke', 'var(--rgx-kalshi)').attr('stroke-width', 2);
    svg.append('path').attr('d', d3.line().curve(d3.curveStepAfter)(rows.map((r) => [x(r.i), y(r.best_so_far)])))
      .attr('fill', 'none').attr('stroke', 'var(--rgx-ours)').attr('stroke-width', 2).attr('stroke-linejoin', 'round');
    svg.append('text').attr('x', W - 12).attr('y', y(kal) - 6).attr('text-anchor', 'end').text('Kalshi ' + R.b3(kal));
    const tip = R.tip(el);
    const layer = svg.append('g');
    R.hover(svg, { x0: ml, x1: W - 10, y0: mt, y1: H - mb }, rows.map((r) => x(r.i)), (j) => {
      const r = rows[j];
      layer.selectAll('*').remove();
      layer.append('circle').attr('cx', x(r.i)).attr('cy', y(r.brier_ours)).attr('r', 5)
        .attr('fill', 'var(--rgx-ring)').attr('stroke', 'var(--color-fg)').attr('stroke-width', 2);
      tip.show(`Try ${r.i} · ${r.stage_label}`, [
        { value: r.changed, label: '' },
        { value: R.b3(r.brier_ours), label: 'Brier, this setting' },
        { key: 'ours', value: R.b3(r.best_so_far), label: 'best so far' },
        { key: 'kalshi', value: R.b3(r.brier_kalshi), label: 'Kalshi' },
      ], x(r.i), y(r.brier_ours));
    }, () => { layer.selectAll('*').remove(); tip.hide(); });
  });

  // ---- her points by start time --------------------------------------------------------------------
  dash.draw('tod', (el) => {
    const st = R.ready(el, 'time_of_day');
    if (!st) return;
    const side = el.dataset.side;
    const all = st[0].data.filter((r) => r.local_hour != null);
    const rows = all.filter((r) => r[side + '_resid'] != null).sort((a, b) => a.local_hour - b.local_hour);
    if (!rows.length) { el.replaceChildren(); return; }
    const m = 1.1 * d3.max(all, (r) => Math.max(Math.abs(r.serve_resid || 0), Math.abs(r.return_resid || 0)));
    const W = Math.max(240, el.clientWidth);
    const H = 220, mt = 10, mb = 30;
    const svg = R.svg(el, W, H, `Her ${side} points against the network's expectation, by local start hour, for ${rows.length} matches`);
    const y = d3.scaleLinear([-m, m], [H - mb, mt]).nice();
    const yTicks = y.ticks(5);
    const ml = R.textWidth(svg, yTicks.map((d) => d3.format('+.1f')(d))) + 10;
    const h0 = Math.floor(d3.min(rows, (r) => r.local_hour)) - 0.5;
    const h1 = Math.ceil(d3.max(rows, (r) => r.local_hour)) + 0.5;
    const x = d3.scaleLinear([h0, h1], [ml, W - 10]);
    svg.append('g').attr('class', 'rgx-grid').selectAll('line').data(yTicks).join('line')
      .attr('x1', ml).attr('x2', W - 10).attr('y1', (d) => y(d)).attr('y2', (d) => y(d));
    svg.append('line').attr('class', 'rgx-ref').attr('x1', ml).attr('x2', W - 10).attr('y1', y(0)).attr('y2', y(0));
    svg.append('g').selectAll('text').data(yTicks).join('text').attr('x', ml - 8).attr('y', (d) => y(d))
      .attr('dy', '0.32em').attr('text-anchor', 'end').text((d) => (d === 0 ? '0' : d3.format('+.1f')(d)));
    // hour ticks: the smallest step whose labels fit (about 56 px each)
    const fit = Math.max(2, Math.floor((W - ml - 10) / 56));
    const step = [1, 2, 3, 4, 6].find((s) => (h1 - h0) / s <= fit) || 6;
    const xt = d3.range(Math.ceil(h0 / step) * step, h1, step);
    svg.append('g').selectAll('text').data(xt).join('text').attr('x', (d) => x(d)).attr('y', H - mb + 16)
      .attr('text-anchor', 'middle').text((d) => d3.format('02d')(d) + ':00');
    svg.append('line').attr('class', 'rgx-ref').attr('x1', x(13)).attr('x2', x(13)).attr('y1', mt).attr('y2', H - mb);
    svg.append('g').selectAll('circle').data(rows).join('circle').attr('cx', (r) => x(r.local_hour)).attr('cy', (r) => y(r[side + '_resid']))
      .attr('r', 4).attr('fill', 'var(--rgx-muted)').attr('stroke', 'var(--rgx-ring)').attr('stroke-width', 2);
    const tip = R.tip(el);
    const layer = svg.append('g');
    const pts = rows.map((r) => [x(r.local_hour), y(r[side + '_resid'])]);
    const del = d3.Delaunay.from(pts);
    let cur = null;
    const show = (i) => {
      cur = i;
      const r = rows[i];
      layer.selectAll('*').remove();
      layer.append('circle').attr('cx', pts[i][0]).attr('cy', pts[i][1]).attr('r', 5)
        .attr('fill', 'var(--rgx-ring)').attr('stroke', 'var(--color-fg)').attr('stroke-width', 2);
      tip.show(`${r.tournament}, ${r.date}`, [
        { value: R.s3(r[side + '_resid']), label: `log-odds, her ${side} against the network` },
        { value: R.format(r.local_hour, 'hour'), label: 'local start' },
        { value: R.format(r[side + '_points'], 'int'), label: `${side} points` },
      ], pts[i][0], pts[i][1]);
    };
    const hide = () => { cur = null; layer.selectAll('*').remove(); tip.hide(); };
    svg.append('rect').attr('x', ml).attr('y', mt).attr('width', W - 10 - ml).attr('height', H - mb - mt).attr('fill', 'transparent')
      .on('pointermove', (ev) => { const [px, py] = d3.pointer(ev, svg.node()); show(del.find(px, py)); })
      .on('pointerleave', hide);
    svg.attr('tabindex', 0).on('focus', () => show(cur ?? 0)).on('blur', hide).on('keydown', (ev) => {
      if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return;
      ev.preventDefault();
      show(Math.max(0, Math.min(rows.length - 1, (cur ?? 0) + (ev.key === 'ArrowLeft' ? -1 : 1))));
    });
  });

  // ---- how late the set markets close --------------------------------------------------------------
  dash.draw('lag', (el) => {
    const st = R.ready(el, 'set_lag');
    if (!st) return;
    const rows = st[0].data.filter((r) => r.lag_min != null);
    if (!rows.length) { el.replaceChildren(); return; }
    const lanes = [['Set markets', rows.filter((r) => !r.last_set)], ['Match market, last set', rows.filter((r) => r.last_set)]];
    const W = Math.max(280, el.clientWidth);
    const svgProbe = R.svg(el, W, 10, '');
    const ml = Math.min(W * 0.4, R.textWidth(svgProbe, lanes.map((l) => l[0])) + 14);
    const x = d3.scaleLinear([0, Math.max(10, d3.max(rows, (r) => r.lag_min))], [ml, W - 14]).nice();
    // stack dots that would overlap: each lane grows as tall as it needs
    const R2 = 9;
    const placed = lanes.map(([, rs]) => {
      const out = [];
      for (const r of [...rs].sort((a, b) => a.lag_min - b.lag_min)) {
        const cx = x(r.lag_min);
        let k = 0;
        while (out.some((o) => Math.abs(o.cx - cx) < R2 && o.k === k)) k++;
        out.push({ r, cx, k });
      }
      return out;
    });
    const laneH = placed.map((p) => Math.max(28, (d3.max(p, (o) => o.k) + 1) * R2 + 16));
    const mt = 8, mb = 40;
    const H = mt + d3.sum(laneH) + mb;
    const svg = R.svg(el, W, H, `Minutes from a set's last point to the close of its Kalshi market, for ${rows.length} set ends`);
    const ticks = x.ticks(Math.max(2, Math.floor((W - ml) / 60)));
    svg.append('g').attr('class', 'rgx-grid').selectAll('line').data(ticks).join('line')
      .attr('x1', (d) => x(d)).attr('x2', (d) => x(d)).attr('y1', mt).attr('y2', H - mb);
    svg.append('g').selectAll('text').data(ticks).join('text').attr('x', (d) => x(d)).attr('y', H - mb + 16)
      .attr('text-anchor', 'middle').text((d) => d3.format('d')(d));
    svg.append('text').attr('x', ml).attr('y', H - 6).text("Minutes from the set's last point to the market's close");
    const all = [];
    let top = mt;
    lanes.forEach(([name, rs], li) => {
      const base = top + laneH[li] - 10;
      svg.append('text').attr('x', ml - 12).attr('y', base - 4).attr('text-anchor', 'end').text(name);
      for (const o of placed[li]) {
        const cy = base - 4 - o.k * R2;
        svg.append('circle').attr('cx', o.cx).attr('cy', cy).attr('r', 4).attr('fill', 'var(--rgx-muted)')
          .attr('stroke', 'var(--rgx-ring)').attr('stroke-width', 2);
        all.push({ r: o.r, cx: o.cx, cy });
      }
      if (rs.length) {
        const med = d3.median(rs, (r) => r.lag_min);
        svg.append('line').attr('x1', x(med)).attr('x2', x(med)).attr('y1', top + 2).attr('y2', base + 4)
          .attr('stroke', 'var(--color-fg)').attr('stroke-width', 2);
      }
      top += laneH[li];
    });
    const tip = R.tip(el);
    const layer = svg.append('g');
    const del = d3.Delaunay.from(all.map((a) => [a.cx, a.cy]));
    const order = d3.range(all.length).sort((a, b) => all[a].cx - all[b].cx);
    let cur = null;
    const show = (i) => {
      cur = i;
      const a = all[i], r = a.r;
      layer.selectAll('*').remove();
      layer.append('circle').attr('cx', a.cx).attr('cy', a.cy).attr('r', 5)
        .attr('fill', 'var(--rgx-ring)').attr('stroke', 'var(--color-fg)').attr('stroke-width', 2);
      const lines = [
        { value: R.format(r.lag_min, 'min') + ' min', label: 'to the close' },
        { value: R.format(r.lag_min_no_anchor, 'min') + ' min', label: 'lined up without close times' },
      ];
      if (r.next_set_games_seen != null) lines.push({ value: String(r.next_set_games_seen), label: "games of the next set before the main pipeline's checkpoint" });
      tip.show(`${r.opponent}, ${r.date}, set ${r.set}`, lines, a.cx, a.cy);
    };
    const hide = () => { cur = null; layer.selectAll('*').remove(); tip.hide(); };
    svg.append('rect').attr('x', 0).attr('y', mt).attr('width', W).attr('height', H - mt - mb).attr('fill', 'transparent')
      .on('pointermove', (ev) => { const [px, py] = d3.pointer(ev, svg.node()); show(del.find(px, py)); })
      .on('pointerleave', hide);
    svg.attr('tabindex', 0).on('focus', () => show(cur ?? order[0])).on('blur', hide).on('keydown', (ev) => {
      if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return;
      ev.preventDefault();
      const pos = Math.max(0, Math.min(order.length - 1, order.indexOf(cur ?? order[0]) + (ev.key === 'ArrowLeft' ? -1 : 1)));
      show(order[pos]);
    });
  });
})();
