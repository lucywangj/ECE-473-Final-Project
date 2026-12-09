// Charts: the score panels, one match by game and by minute, and error by part of the match.
(function () {
  const R = window.RGX;
  const CFG = ['blind', 'tuned_inputs', 'tuned_all', 'history_inputs', 'history_all'];
  const color = (f, sel) => (f === 'kalshi' ? 'var(--rgx-kalshi)' : f === sel ? 'var(--rgx-ours)' : f === 'blind' ? 'var(--rgx-alt)' : 'var(--rgx-muted)');
  const keyCls = (f, sel) => (f === 'kalshi' ? 'kalshi' : f === sel ? 'ours' : f === 'blind' ? 'alt' : '');
  const series = (sel) => ['kalshi', sel].concat(sel !== 'blind' ? ['blind'] : []);
  const seriesName = (f, sel) => (f === 'kalshi' ? 'Kalshi' : f === sel ? 'Ours: ' + R.label(f, true) : 'Ours: untuned');

  // ---- ours minus Kalshi, one panel per set of matches ----------------------------------------
  dash.draw('forest', (el) => {
    const st = R.ready(el, 'scores');
    if (!st) return;
    const all = st[0].data;
    const sel = R.setting();
    const rows = CFG.map((c) => all.find((r) => r.config === c && r.matches_set === el.dataset.set && r.checkpoints === el.dataset.cp)).filter(Boolean);
    const shown = all.filter((r) => (r.checkpoints === 'all' && ['rg', 'post', 'pre'].includes(r.matches_set))
      || (r.checkpoints === 'pre-match' && /_all$/.test(r.matches_set)));
    // one range for every panel: the widest interval shown, up to the next 0.05, at most 0.15 (past it: arrows)
    const CAP = 0.15;
    const widest = d3.max(shown, (r) => Math.max(Math.abs(r.diff_lo), Math.abs(r.diff_hi))) || 0.05;
    const ext = Math.min(CAP, Math.ceil(widest / 0.05 - 1e-9) * 0.05);
    const W = Math.max(300, el.clientWidth);
    const rowH = 26, mt = 4, mb = W >= 420 ? 40 : 26;
    const H = mt + rows.length * rowH + mb;
    const selRow = rows.find((r) => r.config === sel);
    const svg = R.svg(el, W, H, `Ours minus Kalshi, Brier score, for ${rows.length} settings of our model`
      + (selRow ? `; the chosen setting ${R.s3(selRow.diff)} (95% interval ${R.s3(selRow.diff_lo)} to ${R.s3(selRow.diff_hi)})` : ''));
    const labels = rows.map((r) => R.label(r.config, true));
    const ml = Math.min(W * 0.42, R.textWidth(svg, labels) + 14);
    const mr = Math.max(12, R.textWidth(svg, ['+0.000 ▸']) + 8);
    const x = d3.scaleLinear([-ext, ext], [ml, W - mr]);
    const [d0, d1] = x.domain();
    const clip = (v) => Math.max(d0, Math.min(d1, v));
    const yRow = (i) => mt + i * rowH + rowH / 2;
    const ticks = x.ticks(W >= 520 ? 6 : 4);
    svg.append('g').attr('class', 'rgx-grid').selectAll('line').data(ticks).join('line')
      .attr('x1', (d) => x(d)).attr('x2', (d) => x(d)).attr('y1', mt).attr('y2', H - mb);
    svg.append('line').attr('class', 'rgx-ref').attr('x1', x(0)).attr('x2', x(0)).attr('y1', mt - 2).attr('y2', H - mb + 2);
    svg.append('g').selectAll('text').data(ticks).join('text').attr('x', (d) => x(d)).attr('y', H - mb + 16)
      .attr('text-anchor', 'middle').text((d) => (d === 0 ? '0' : d3.format('+.2~f')(d)));
    if (mb > 30) {
      svg.append('text').attr('x', x(0) - 6).attr('y', H - 4).attr('text-anchor', 'end').text('← ours better');
      svg.append('text').attr('x', x(0) + 6).attr('y', H - 4).text('ours worse →');
    }
    const tip = R.tip(el);
    rows.forEach((r, i) => {
      const yy = yRow(i);
      const c = color(r.config, sel);
      const g = svg.append('g');
      g.append('text').attr('x', ml - 12).attr('y', yy).attr('dy', '0.32em').attr('text-anchor', 'end')
        .attr('class', r.config === sel ? 'rgx-strong' : null).text(labels[i]);
      g.append('line').attr('x1', x(clip(r.diff_lo))).attr('x2', x(clip(r.diff_hi))).attr('y1', yy).attr('y2', yy)
        .attr('stroke', c).attr('stroke-width', 2).attr('stroke-linecap', 'round');
      for (const [v, dir] of [[r.diff_lo, -1], [r.diff_hi, 1]]) {
        if ((dir < 0 && v < d0) || (dir > 0 && v > d1)) {
          const ex = x(dir < 0 ? d0 : d1);
          g.append('path').attr('d', `M${ex + dir * 6},${yy} L${ex},${yy - 4} L${ex},${yy + 4} Z`).attr('fill', c);
        }
      }
      const hollow = r.tuned_on_these !== 'no';
      g.append('circle').attr('cx', x(clip(r.diff))).attr('cy', yy).attr('r', hollow ? 4 : 5)
        .attr('fill', hollow ? 'var(--rgx-ring)' : c).attr('stroke', hollow ? c : 'var(--rgx-ring)').attr('stroke-width', 2);
      if (r.diff > d1 || r.diff < d0) {
        g.append('text').attr('x', r.diff > d1 ? x(d1) + 10 : x(d0) - 10).attr('y', yy - 9)
          .attr('text-anchor', r.diff > d1 ? 'start' : 'end').text(R.s3(r.diff));
      }
      const hit = g.append('rect').attr('x', 0).attr('y', yy - rowH / 2).attr('width', W).attr('height', rowH)
        .attr('fill', 'transparent').attr('tabindex', 0)
        .attr('aria-label', `${R.label(r.config)}: ours minus Kalshi ${R.s3(r.diff)}`);
      const show = () => {
        const note = r.tuned_on_these === 'yes' ? ' · tuned on these matches' : r.tuned_on_these === 'partly' ? ' · tuned on some of these' : '';
        tip.show(R.label(r.config) + note, [
          { value: R.s3(r.diff), label: 'ours minus Kalshi' },
          { value: R.s3(r.diff_lo) + ' to ' + R.s3(r.diff_hi), label: '95% interval' },
          { key: keyCls(r.config, sel), value: R.b3(r.brier_ours), label: 'Brier, ours' },
          { key: 'kalshi', value: R.b3(r.brier_kalshi), label: 'Brier, Kalshi' },
        ], x(clip(r.diff)), yy);
      };
      hit.on('pointermove', show).on('focus', show).on('pointerleave', () => tip.hide()).on('blur', () => tip.hide());
    });
  });

  // ---- one match, after every game ---------------------------------------------------------------
  dash.draw('match-games', (el) => {
    const st = R.ready(el, 'games');
    if (!st) return;
    const ev = R.event(st[0].data);
    const rows = st[0].data.filter((r) => r.event === ev).sort((a, b) => a.idx - b.idx);
    if (!rows.length) { el.replaceChildren(); return; }
    const sel = R.setting();
    const last = rows[rows.length - 1];
    const S = series(sel).filter((f) => rows.some((r) => r['p_' + f] != null));
    const W = Math.max(300, el.clientWidth);
    const H = 300, mt = 12, mb = 30;
    const atEnd = S.filter((f) => last['p_' + f] != null);
    const svg = R.svg(el, W, H, `Chance Swiatek wins after each game against ${last.opponent}: `
      + S.map((f) => `${seriesName(f, sel)} from ${R.pct(rows[0]['p_' + f])} to ${R.pct(last['p_' + f])}`).join('; ')
      + (last.won ? '. She won.' : '. She lost.'));
    const yTicks = [0, 0.25, 0.5, 0.75, 1];
    const ml = R.textWidth(svg, yTicks.map(R.pct)) + 10;
    const endText = (f) => (f === 'kalshi' ? 'Kalshi ' : f === sel ? 'Ours ' : 'Untuned ') + R.pct(last['p_' + f]);
    const wide = W >= 480;
    const mr = wide && atEnd.length ? R.textWidth(svg, atEnd.map(endText)) + 20 : 14;
    const x = d3.scaleLinear([0, rows.length - 1], [ml, W - mr]);
    const y = d3.scaleLinear([0, 1], [H - mb, mt]);
    svg.append('g').attr('class', 'rgx-grid').selectAll('line').data(yTicks).join('line')
      .attr('x1', ml).attr('x2', W - mr).attr('y1', (d) => y(d)).attr('y2', (d) => y(d));
    svg.append('g').selectAll('text').data(yTicks).join('text').attr('x', ml - 8).attr('y', (d) => y(d))
      .attr('dy', '0.32em').attr('text-anchor', 'end').text(R.pct);
    // sets: boundaries between them, and a label under each
    const sets = d3.groups(rows.filter((r) => r.kind === 'game'), (r) => r.set_no);
    svg.append('text').attr('x', x(0)).attr('y', H - mb + 18).attr('text-anchor', 'start').text('Start');
    sets.forEach(([k, g], i) => {
      const a = g[0].idx, b = g[g.length - 1].idx;
      if (i > 0) svg.append('line').attr('class', 'rgx-ref').attr('x1', x(a - 0.5)).attr('x2', x(a - 0.5)).attr('y1', mt).attr('y2', H - mb);
      const cx = x((a + b) / 2);
      if (b > a || sets.length === 1) svg.append('text').attr('x', cx).attr('y', H - mb + 18).attr('text-anchor', 'middle').text('Set ' + k);
    });
    for (const f of S) {
      svg.append('path').datum(rows.filter((r) => r['p_' + f] != null))
        .attr('d', d3.line().x((r) => x(r.idx)).y((r) => y(r['p_' + f])))
        .attr('fill', 'none').attr('stroke', color(f, sel)).attr('stroke-width', 2)
        .attr('stroke-linejoin', 'round').attr('stroke-linecap', 'round');
      if (last['p_' + f] == null) continue;
      svg.append('circle').attr('cx', x(last.idx)).attr('cy', y(last['p_' + f])).attr('r', 4)
        .attr('fill', color(f, sel)).attr('stroke', 'var(--rgx-ring)').attr('stroke-width', 2);
    }
    if (wide && atEnd.length) {
      const ys = atEnd.map((f) => y(last['p_' + f])).sort((a, b) => a - b);
      if (d3.pairs(ys).every(([a, b]) => b - a >= 14)) {
        for (const f of atEnd) svg.append('text').attr('x', x(last.idx) + 10).attr('y', y(last['p_' + f])).attr('dy', '0.32em').text(endText(f));
      }
    }
    const tip = R.tip(el);
    const layer = svg.append('g');
    R.hover(svg, { x0: ml, x1: W - mr, y0: mt, y1: H - mb }, rows.map((r) => x(r.idx)), (i) => {
      const r = rows[i];
      layer.selectAll('*').remove();
      layer.append('line').attr('class', 'rgx-cross').attr('x1', x(r.idx)).attr('x2', x(r.idx)).attr('y1', mt).attr('y2', H - mb);
      for (const f of S) {
        if (r['p_' + f] == null) continue;
        layer.append('circle').attr('cx', x(r.idx)).attr('cy', y(r['p_' + f])).attr('r', 4)
          .attr('fill', color(f, sel)).attr('stroke', 'var(--rgx-ring)').attr('stroke-width', 2);
      }
      tip.show(r.kind === 'pre' ? 'Before the first point' : `After game ${r.game_no} of the match: ${r.score}`,
        S.filter((f) => r['p_' + f] != null)
          .map((f) => ({ key: keyCls(f, sel), value: R.pct(r['p_' + f]), label: seriesName(f, sel) })),
        x(r.idx), y(0.5));
    }, () => { layer.selectAll('*').remove(); tip.hide(); });
  });

  // ---- the same match against the clock --------------------------------------------------------
  dash.draw('match-minutes', (el) => {
    const st = R.ready(el, 'points', 'kalshi_path', 'games');
    if (!st) return;
    const ev = R.event(st[2].data);
    const pts = st[0].data.filter((r) => r.event === ev).sort((a, b) => a.pt - b.pt);
    const kp = st[1].data.filter((r) => r.event === ev).sort((a, b) => a.minute - b.minute);
    if (!pts.length) { el.replaceChildren(); return; }
    const sel = R.setting();
    const S = series(sel);
    const W = Math.max(300, el.clientWidth);
    const H = 300, mt = 16, mb = 44;
    const lastPt = pts[pts.length - 1];
    const svg = R.svg(el, W, H, `Chance Swiatek wins by minute: Kalshi's price between games and our forecast after every point, over ${Math.round(lastPt.minute)} minutes`);
    const yTicks = [0, 0.25, 0.5, 0.75, 1];
    const ml = R.textWidth(svg, yTicks.map(R.pct)) + 10;
    const mr = 14;
    const x0 = Math.min(0, kp.length ? kp[0].minute : 0);
    const x1 = Math.max(lastPt.minute, kp.length ? kp[kp.length - 1].minute : 0);
    const x = d3.scaleLinear([x0, x1], [ml, W - mr]);
    const y = d3.scaleLinear([0, 1], [H - mb, mt]);
    svg.append('g').attr('class', 'rgx-grid').selectAll('line').data(yTicks).join('line')
      .attr('x1', ml).attr('x2', W - mr).attr('y1', (d) => y(d)).attr('y2', (d) => y(d));
    svg.append('g').selectAll('text').data(yTicks).join('text').attr('x', ml - 8).attr('y', (d) => y(d))
      .attr('dy', '0.32em').attr('text-anchor', 'end').text(R.pct);
    const xt = x.ticks(Math.max(2, Math.floor((W - ml - mr) / 70)));
    svg.append('g').selectAll('text').data(xt).join('text').attr('x', (d) => x(d)).attr('y', H - mb + 16)
      .attr('text-anchor', 'middle').text((d) => d3.format('d')(d));
    svg.append('text').attr('x', ml).attr('y', H - 6).text('Minutes from the first point');
    const ends = pts.filter((p) => p.set_end && p.pt < lastPt.pt);
    ends.forEach((p, i) => {
      svg.append('line').attr('class', 'rgx-ref').attr('x1', x(p.minute)).attr('x2', x(p.minute)).attr('y1', mt).attr('y2', H - mb);
      svg.append('text').attr('x', x(p.minute) + 4).attr('y', mt - 4).text('Set ' + (i + 1) + ' ends');
    });
    const step = d3.line().curve(d3.curveStepAfter);
    if (kp.length) {
      svg.append('path').attr('d', step(kp.map((r) => [x(r.minute), y(r.p_kalshi)])))
        .attr('fill', 'none').attr('stroke', color('kalshi', sel)).attr('stroke-width', 2).attr('stroke-linejoin', 'round');
    }
    for (const f of S.filter((f) => f !== 'kalshi')) {
      svg.append('path').attr('d', step(pts.filter((r) => r['p_' + f] != null).map((r) => [x(r.minute), y(r['p_' + f])])))
        .attr('fill', 'none').attr('stroke', color(f, sel)).attr('stroke-width', 2).attr('stroke-linejoin', 'round');
    }
    const tip = R.tip(el);
    const layer = svg.append('g');
    const kAt = (m) => { const i = d3.bisectRight(kp.map((r) => r.minute), m) - 1; return i >= 0 ? kp[i].p_kalshi : null; };
    const fmtScore = (s) => { const [a, b] = String(s).split(' '); return `sets ${a}, games ${b}`; };
    R.hover(svg, { x0: ml, x1: W - mr, y0: mt, y1: H - mb }, pts.map((p) => x(p.minute)), (i) => {
      const p = pts[i];
      layer.selectAll('*').remove();
      layer.append('line').attr('class', 'rgx-cross').attr('x1', x(p.minute)).attr('x2', x(p.minute)).attr('y1', mt).attr('y2', H - mb);
      const vals = S.map((f) => [f, f === 'kalshi' ? kAt(p.minute) : p['p_' + f]]);
      for (const [f, v] of vals) {
        if (v == null) continue;
        layer.append('circle').attr('cx', x(p.minute)).attr('cy', y(v)).attr('r', 4)
          .attr('fill', color(f, sel)).attr('stroke', 'var(--rgx-ring)').attr('stroke-width', 2);
      }
      tip.show(p.pt === 0 ? 'Before the first point' : `Minute ${d3.format('.0f')(p.minute)}, after point ${p.pt}: ${fmtScore(p.score)}`,
        vals.filter(([, v]) => v != null)
          .map(([f, v]) => ({ key: keyCls(f, sel), value: R.pct(v), label: seriesName(f, sel) })), x(p.minute), y(0.5));
    }, () => { layer.selectAll('*').remove(); tip.hide(); });
  });

  // ---- error by part of the match ------------------------------------------------------------------
  const STAGES = ['Before the first point', 'Set 1', 'Set 2', 'Set 3'];
  dash.draw('stages', (el) => {
    const st = R.ready(el, 'stages');
    if (!st) return;
    const all = st[0].data;
    const grp = el.dataset.group;
    const sel = R.setting();
    const S = series(sel).filter((f) => all.some((r) => r.forecaster === f));
    const rows = all.filter((r) => r.group === grp && S.includes(r.forecaster));
    const stages = STAGES.filter((s) => rows.some((r) => r.stage === s));
    if (!stages.length) { el.replaceChildren(); return; }
    const ymax = d3.max(all.filter((r) => S.includes(r.forecaster)), (r) => r.brier) || 0.25;
    const W = Math.max(240, el.clientWidth);
    const H = 220, mt = 10, mb = 28;
    const svg = R.svg(el, W, H, 'Brier score by part of the match: '
      + S.map((f) => `${seriesName(f, sel)} ` + stages.map((s) => R.b3((rows.find((r) => r.forecaster === f && r.stage === s) || {}).brier)).join(', ')).join('; '));
    const y = d3.scaleLinear([0, ymax * 1.08], [H - mb, mt]).nice();
    const yTicks = y.ticks(4);
    const ml = R.textWidth(svg, yTicks.map((d) => d3.format('.2f')(d))) + 10;
    const x = d3.scalePoint(stages, [ml, W - 12]).padding(0.4);
    svg.append('g').attr('class', 'rgx-grid').selectAll('line').data(yTicks).join('line')
      .attr('x1', ml).attr('x2', W - 12).attr('y1', (d) => y(d)).attr('y2', (d) => y(d));
    svg.append('g').selectAll('text').data(yTicks).join('text').attr('x', ml - 8).attr('y', (d) => y(d))
      .attr('dy', '0.32em').attr('text-anchor', 'end').text((d) => d3.format('.2f')(d));
    svg.append('g').selectAll('text').data(stages).join('text').attr('x', (d) => x(d)).attr('y', H - mb + 18)
      .attr('text-anchor', 'middle').text((d) => (d === STAGES[0] ? 'Before' : d));
    for (const f of S) {
      const pts = stages.map((s) => rows.find((r) => r.forecaster === f && r.stage === s)).filter(Boolean);
      svg.append('path').attr('d', d3.line()(pts.map((r) => [x(r.stage), y(r.brier)])))
        .attr('fill', 'none').attr('stroke', color(f, sel)).attr('stroke-width', 2).attr('stroke-linejoin', 'round');
      svg.append('g').selectAll('circle').data(pts).join('circle').attr('cx', (r) => x(r.stage)).attr('cy', (r) => y(r.brier))
        .attr('r', 4).attr('fill', color(f, sel)).attr('stroke', 'var(--rgx-ring)').attr('stroke-width', 2);
    }
    const tip = R.tip(el);
    const layer = svg.append('g');
    R.hover(svg, { x0: ml, x1: W - 12, y0: mt, y1: H - mb }, stages.map((s) => x(s)), (i) => {
      const s = stages[i];
      layer.selectAll('*').remove();
      layer.append('line').attr('class', 'rgx-cross').attr('x1', x(s)).attr('x2', x(s)).attr('y1', mt).attr('y2', H - mb);
      const n = (rows.find((r) => r.stage === s) || {}).matches;
      tip.show(`${s} · ${n} ${n === 1 ? 'match' : 'matches'}`, S.map((f) => {
        const r = rows.find((q) => q.forecaster === f && q.stage === s);
        return { key: keyCls(f, sel), value: R.b3(r && r.brier), label: seriesName(f, sel) };
      }), x(s), y(ymax / 2));
    }, () => { layer.selectAll('*').remove(); tip.hide(); });
  });
})();
