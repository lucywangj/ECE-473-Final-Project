// Shared state, helpers, calculations and the small drawings (numbers, words, pickers, tables).
(function () {
  const R = (window.RGX = window.RGX || {});
  const FORECASTERS = ['kalshi', 'blind', 'tuned_inputs', 'tuned_all', 'history_inputs', 'history_all'];
  R.FORECASTERS = FORECASTERS;
  R.state = { setting: null, event: null };

  // ---- the setting picker (static HTML); its options also name the settings ---------------
  const pickers = document.querySelectorAll('select[data-rgx="setting"]');
  for (const sel of pickers) {
    if (!R.state.setting) R.state.setting = sel.value;
    sel.addEventListener('change', () => {
      R.state.setting = sel.value;
      for (const other of document.querySelectorAll('select[data-rgx="setting"]')) other.value = sel.value;
      R.redraw();
    });
  }
  R.setting = () => R.state.setting || 'history_all';
  R.label = (id, short) => {
    if (id === 'kalshi') return 'Kalshi';
    const opt = document.querySelector('select[data-rgx="setting"] option[value="' + id + '"]');
    if (!opt) return id;
    return short ? opt.dataset.short || opt.textContent : opt.textContent;
  };
  R.redraw = () => {
    for (const n of ['forest', 'match-games', 'match-minutes', 'match-line', 'stages', 'settings-table']) dash.draw(n);
  };

  // ---- formatting -----------------------------------------------------------------------
  R.pct = (v) => (v == null ? '—' : d3.format('.0%')(v));
  R.b3 = (v) => (v == null ? '—' : d3.format('.3f')(v));
  R.s3 = (v) => (v == null ? '—' : d3.format('+.3f')(v));
  R.format = (v, f) => {
    if (v == null || (typeof v === 'number' && !isFinite(v))) return '—';
    if (typeof v !== 'number') return String(v);
    if (f === 'int') return d3.format(',d')(v);
    if (f === 'pct') return R.pct(v);
    if (f === 'min') return d3.format('.1f')(v);
    if (f === 'signed') return R.s3(v);
    if (f === 'hour') { const t = Math.round(v * 60); return d3.format('02d')(Math.floor(t / 60) % 24) + ':' + d3.format('02d')(t % 60); }
    return R.b3(v);
  };
  R.find = (rows, where) => {
    const conds = where.split('&').map((c) => c.split('=').map(decodeURIComponent));
    return rows.find((r) => conds.every(([k, v]) => String(r[k]) === v));
  };

  // ---- status: skeleton while loading, a message in place if a source failed -------------
  R.ready = (el, ...ids) => {
    const st = ids.map((id) => dash.data(id));
    const bad = st.find((s) => s.status !== 'ok');
    if (!bad) { el.classList.remove('dash-skeleton'); return st; }
    if (bad.status === 'loading') { el.classList.add('dash-skeleton'); el.replaceChildren(); return null; }
    el.classList.remove('dash-skeleton');
    const p = document.createElement('p');
    p.className = 'rgx-fail';
    p.textContent = bad.status === 'error' ? 'This part did not load.' : '—';
    el.replaceChildren(p);
    return null;
  };

  // ---- svg and tooltip helpers -----------------------------------------------------------
  R.svg = (el, w, h, label) => {
    el.replaceChildren();
    return d3.select(el).append('svg').attr('width', w).attr('height', h).attr('viewBox', `0 0 ${w} ${h}`)
      .attr('role', 'img').attr('aria-label', label);
  };
  R.textWidth = (svg, strings) => {
    const g = svg.append('g');
    let w = 0;
    for (const s of strings) w = Math.max(w, g.append('text').text(s).node().getComputedTextLength());
    g.remove();
    return w;
  };
  R.tip = (host) => {
    const t = document.createElement('div');
    t.className = 'rgx-tip';
    t.hidden = true;
    host.append(t);
    return {
      show(title, rows, x, y) {
        t.replaceChildren();
        if (title) {
          const h = document.createElement('div');
          h.className = 'rgx-tip-title';
          h.textContent = title;
          t.append(h);
        }
        for (const r of rows) {
          const line = document.createElement('div');
          line.className = 'rgx-tip-row';
          if (r.key) {
            const k = document.createElement('i');
            k.className = 'rgx-key ' + r.key;
            line.append(k);
          }
          const v = document.createElement('span');
          v.className = 'v';
          v.textContent = r.value;
          const l = document.createElement('span');
          l.className = 'l';
          l.textContent = r.label;
          line.append(v, l);
          t.append(line);
        }
        t.hidden = false;
        const W = host.clientWidth;
        const tw = t.offsetWidth;
        const th = t.offsetHeight;
        let left = x + 14;
        if (left + tw > W) left = Math.max(0, x - tw - 14);
        t.style.left = left + 'px';
        t.style.top = Math.max(0, y - th / 2) + 'px';
      },
      hide() { t.hidden = true; },
    };
  };
  // A crosshair layer over [x0, x1] that snaps to the nearest of xs and also follows the arrow keys.
  R.hover = (svg, box, xs, onShow, onHide) => {
    let cur = null;
    const rect = svg.append('rect').attr('x', box.x0).attr('y', box.y0).attr('width', Math.max(0, box.x1 - box.x0))
      .attr('height', Math.max(0, box.y1 - box.y0)).attr('fill', 'transparent').style('cursor', 'crosshair');
    const nearest = (px) => d3.minIndex(xs, (x) => Math.abs(x - px));
    rect.on('pointermove', (ev) => { cur = nearest(d3.pointer(ev, svg.node())[0]); onShow(cur); })
      .on('pointerleave', () => { cur = null; onHide(); });
    svg.attr('tabindex', 0)
      .on('focus', () => { cur = cur ?? xs.length - 1; onShow(cur); })
      .on('blur', () => onHide())
      .on('keydown', (ev) => {
        if (ev.key !== 'ArrowLeft' && ev.key !== 'ArrowRight') return;
        ev.preventDefault();
        cur = Math.max(0, Math.min(xs.length - 1, (cur ?? 0) + (ev.key === 'ArrowLeft' ? -1 : 1)));
        onShow(cur);
      });
  };

  // ---- the chosen match --------------------------------------------------------------------
  R.matches = (games) => {
    const seen = new Map();
    for (const r of games) if (!seen.has(r.event)) seen.set(r.event, r);
    const order = { rg: 0, post: 1, pre: 2 };
    return [...seen.values()].sort((a, b) => order[a.group] - order[b.group] || (a.date < b.date ? -1 : a.date > b.date ? 1 : 0));
  };
  R.event = (games) => {
    const ms = R.matches(games);
    if (R.state.event && ms.some((m) => m.event === R.state.event)) return R.state.event;
    const rg = ms.filter((m) => m.group === 'rg');
    return (rg.length ? rg[rg.length - 1] : ms[0] || {}).event || null;
  };

  // ---- calculations ------------------------------------------------------------------------
  dash.calc('stages', {
    title: 'Brier score by part of the match',
    description: 'Per match, the mean squared error at its checkpoints in each part of the match (before the first point, set 1, 2, 3); then the mean over the matches that reached it.',
    inputs: ['games'],
    fn: (games) => {
      const F = ['kalshi', 'blind', 'tuned_inputs', 'tuned_all', 'history_inputs', 'history_all'];
      const NAMES = { kalshi: 'Kalshi', blind: 'Untuned', tuned_inputs: 'RG: speed, sharpness', tuned_all: 'RG: all beliefs',
        history_inputs: 'Earlier: speed, sharpness', history_all: 'Earlier: all beliefs' };
      const acc = new Map();
      for (const r of games) {
        const stage = r.kind === 'pre' ? 'Before the first point' : 'Set ' + r.set_no;
        for (const f of F) {
          const p = r['p_' + f];
          if (p == null) continue;
          const k = r.group + '|' + stage + '|' + f;
          if (!acc.has(k)) acc.set(k, { group: r.group, group_label: r.group_label, stage, f, per: new Map() });
          const a = acc.get(k);
          const e = a.per.get(r.event) || [0, 0];
          e[0] += (p - r.won) ** 2;
          e[1] += 1;
          a.per.set(r.event, e);
        }
      }
      const out = [];
      for (const [key, a] of acc) {
        const per = [...a.per.values()].map(([s, n]) => s / n);
        out.push({ key, group: a.group, group_label: a.group_label, stage: a.stage, forecaster: a.f,
          forecaster_label: NAMES[a.f], brier: per.reduce((x, y) => x + y, 0) / per.length, matches: per.length });
      }
      return out;
    },
  });

  dash.calc('match_scores', {
    title: 'Brier score in each match',
    description: 'For each charted match and forecast, the mean squared error over its checkpoints.',
    inputs: ['games'],
    fn: (games) => {
      const F = ['kalshi', 'blind', 'tuned_inputs', 'tuned_all', 'history_inputs', 'history_all'];
      const acc = new Map();
      for (const r of games) {
        for (const f of F) {
          const p = r['p_' + f];
          if (p == null) continue;
          const k = r.event + '|' + f;
          const a = acc.get(k) || { event: r.event, forecaster: f, s: 0, n: 0 };
          a.s += (p - r.won) ** 2;
          a.n += 1;
          acc.set(k, a);
        }
      }
      return [...acc.values()].map((a) => ({ key: a.event + '|' + a.forecaster, event: a.event, forecaster: a.forecaster,
        brier: a.s / a.n, checkpoints: a.n }));
    },
  });

  dash.calc('lag_summary', {
    title: 'How late the set markets close',
    description: 'Median and quartiles of the minutes from a set\'s last point to its market\'s close, and what the main pipeline\'s set-break checkpoint had already seen.',
    inputs: ['set_lag'],
    fn: (lag) => {
      const q = (xs, p) => {
        const s = xs.filter((x) => x != null).sort((a, b) => a - b);
        if (!s.length) return null;
        const i = (s.length - 1) * p;
        const lo = Math.floor(i);
        return s[lo] + (s[Math.min(lo + 1, s.length - 1)] - s[lo]) * (i - lo);
      };
      const cp = lag.filter((r) => r.p_kalshi_checkpoint != null && r.p_kalshi_set_end != null);
      const brier = (k) => cp.reduce((a, r) => a + (r[k] - r.won) ** 2, 0) / cp.length;
      return [{
        n_set_ends: lag.length,
        median_lag_min: q(lag.map((r) => r.lag_min), 0.5),
        q1_lag_min: q(lag.map((r) => r.lag_min), 0.25),
        q3_lag_min: q(lag.map((r) => r.lag_min), 0.75),
        median_lag_no_anchor_min: q(lag.map((r) => r.lag_min_no_anchor), 0.5),
        n_cp: cp.length,
        cp_seen_game: cp.filter((r) => r.next_set_games_seen >= 1).length,
        brier_kalshi_set_end: cp.length ? brier('p_kalshi_set_end') : null,
        brier_kalshi_checkpoint: cp.length ? brier('p_kalshi_checkpoint') : null,
      }];
    },
  });

  dash.calc('tod_summary', {
    title: 'Her points against the network, by start time',
    description: 'Point-weighted mean of the log-odds residual of her serve and return points, for matches starting before 1 pm, from 1 to 5 pm, and from 5 pm local time (and from 1 pm, for the morning knob); '
      + 'then serve and return together, the gap between two groups of start times with its standard error (each match weighted by its points).',
    inputs: ['time_of_day'],
    fn: (tod) => {
      const out = [];
      const parts = [['before 13:00', (h) => h < 13], ['13:00-17:00', (h) => h >= 13 && h < 17],
        ['from 17:00', (h) => h >= 17], ['from 13:00', (h) => h >= 13]];
      // weighted mean and its standard error: sqrt(sum w^2 (x - m)^2) / sum w
      const wmean = (xs, ws) => {
        const W = d3.sum(ws);
        if (!W) return [null, null];
        const m = d3.sum(xs, (x, i) => x * ws[i]) / W;
        return [m, Math.sqrt(d3.sum(xs, (x, i) => (ws[i] * (x - m)) ** 2)) / W];
      };
      for (const side of ['serve', 'return']) {
        for (const [part, test] of parts) {
          const rows = tod.filter((r) => r.local_hour != null && test(r.local_hour) && r[side + '_resid'] != null);
          const [m, se] = wmean(rows.map((r) => r[side + '_resid']), rows.map((r) => r[side + '_points']));
          out.push({ key: side + '|' + part, side, part, resid: m, se, ci: se == null ? null : 2 * se,
            points: d3.sum(rows, (r) => r[side + '_points']), matches: rows.length });
        }
      }
      const both = tod.filter((r) => r.local_hour != null && r.serve_resid != null && r.return_resid != null).map((r) => {
        const n = r.serve_points + r.return_points;
        return { h: r.local_hour, n, x: (r.serve_resid * r.serve_points + r.return_resid * r.return_points) / n };
      });
      for (const [part, test] of [['before 17:00 vs from 17:00', (h) => h < 17], ['before 13:00 vs from 13:00', (h) => h < 13]]) {
        const a = both.filter((r) => test(r.h)), b = both.filter((r) => !test(r.h));
        const [ma, sa] = wmean(a.map((r) => r.x), a.map((r) => r.n));
        const [mb, sb] = wmean(b.map((r) => r.x), b.map((r) => r.n));
        const ok = ma != null && mb != null;
        const se = ok ? Math.hypot(sa, sb) : null;
        out.push({ key: 'gap|' + part, side: 'serve and return', part, resid: ok ? ma - mb : null, se,
          ci: se == null ? null : 2 * se, points: d3.sum(both, (r) => r.n), matches: a.length + b.length });
      }
      return out;
    },
  });

  // ---- numbers and words in sentences --------------------------------------------------------
  dash.draw('num', (el) => {
    const d = dash.data(el.dataset.source);
    if (d.status === 'loading') { el.classList.add('dash-skeleton'); el.textContent = '—'; return; }
    el.classList.remove('dash-skeleton');
    if (d.status !== 'ok' || !Array.isArray(d.data)) { el.textContent = '—'; return; }
    const row = el.dataset.row != null ? d.data[+el.dataset.row] : R.find(d.data, el.dataset.where || '');
    el.textContent = row ? R.format(row[el.dataset.field], el.dataset.fmt) : '—';
  });

  dash.draw('verdict', (el) => {
    const d = dash.data('scores');
    if (d.status !== 'ok') { el.textContent = '—'; return; }
    const ours = el.dataset.ours.split(',').map((k) => R.find(d.data, 'key=' + k));
    const ref = R.find(d.data, 'key=' + el.dataset.ref);
    if (!ref || ours.some((r) => !r)) { el.textContent = '—'; return; }
    const isBelow = ours.map((r) => r.brier_ours < ref.brier_kalshi);
    const below = isBelow.filter(Boolean).length;
    el.textContent = ours.length === 1 ? (below ? 'below' : 'not below')
      : below === ours.length ? 'both below' : below === 0 ? 'both above'
        : isBelow[0] ? 'one below and one above' : 'one above and one below';
  });

  // ---- the match picker (its choices come from the data) -----------------------------------
  dash.draw('match-pick', (sel) => {
    const d = dash.data('games');
    if (d.status !== 'ok') { sel.replaceChildren(); return; }
    const ms = R.matches(d.data);
    const groups = new Map();
    for (const m of ms) {
      if (!groups.has(m.group)) {
        const og = document.createElement('optgroup');
        og.label = m.group_label;
        groups.set(m.group, og);
      }
      groups.get(m.group).append(new Option(m.match + (m.won ? ' · won' : ' · lost'), m.event));
    }
    sel.replaceChildren(...groups.values());
    sel.value = R.event(d.data) || '';
    sel.onchange = () => {
      R.state.event = sel.value;
      for (const n of ['match-games', 'match-minutes', 'match-line', 'match-table']) dash.draw(n);
    };
  });

  dash.draw('match-line', (el) => {
    const st = R.ready(el, 'match_scores', 'games');
    if (!st) return;
    const ev = R.event(st[1].data);
    const sel = R.setting();
    const get = (f) => st[0].data.find((r) => r.event === ev && r.forecaster === f);
    const parts = [['In this match, Kalshi scored ', 'kalshi'], [', ours ', sel]];
    if (sel !== 'blind') parts.push([' and the untuned model ', 'blind']);
    el.replaceChildren();
    for (const [text, f] of parts) {
      const row = get(f);
      el.append(document.createTextNode(text));
      const b = document.createElement('b');
      b.dataset.source = 'match_scores';
      b.dataset.field = 'brier';
      b.dataset.where = 'key=' + encodeURIComponent(ev + '|' + f);
      b.textContent = row ? R.b3(row.brier) : '—';
      el.append(b);
    }
    el.append(document.createTextNode('.'));
  });

  // ---- tables --------------------------------------------------------------------------------
  R.cell = (tr, text, cls) => {
    const td = document.createElement('td');
    td.textContent = text;
    if (cls) td.className = cls;
    tr.append(td);
    return td;
  };

  dash.draw('scores-table', (tb) => {
    const d = dash.data('scores');
    if (d.status !== 'ok') { tb.replaceChildren(); return; }
    const setOrder = ['rg', 'post', 'pre', 'post_all', 'pre_all'];
    const cpOrder = ['all', 'pre-match', 'in-play'];
    const rows = [...d.data].sort((a, b) => setOrder.indexOf(a.matches_set) - setOrder.indexOf(b.matches_set)
      || R.FORECASTERS.indexOf(a.config) - R.FORECASTERS.indexOf(b.config) || cpOrder.indexOf(a.checkpoints) - cpOrder.indexOf(b.checkpoints));
    tb.replaceChildren(...rows.map((r) => {
      const tr = document.createElement('tr');
      tr.dataset.key = encodeURIComponent(r.key);
      R.cell(tr, r.setting);
      R.cell(tr, r.matches_label);
      R.cell(tr, r.checkpoints);
      R.cell(tr, R.format(r.matches, 'int'), 'num');
      R.cell(tr, R.format(r.wins, 'int'), 'num');
      R.cell(tr, R.b3(r.brier_ours), 'num');
      R.cell(tr, R.b3(r.brier_kalshi), 'num');
      R.cell(tr, R.s3(r.diff), 'num');
      R.cell(tr, R.s3(r.diff_lo), 'num');
      R.cell(tr, R.s3(r.diff_hi), 'num');
      R.cell(tr, R.b3(r.logloss_ours), 'num');
      R.cell(tr, R.b3(r.logloss_kalshi), 'num');
      R.cell(tr, r.tuned_on_these);
      return tr;
    }));
  });

  dash.draw('match-table', (tb) => {
    const d = dash.data('games');
    if (d.status !== 'ok') { tb.replaceChildren(); return; }
    const ev = R.event(d.data);
    const rows = d.data.filter((r) => r.event === ev).sort((a, b) => a.idx - b.idx);
    tb.replaceChildren(...rows.map((r) => {
      const tr = document.createElement('tr');
      tr.dataset.key = encodeURIComponent(r.event) + ',' + r.idx;
      R.cell(tr, r.kind === 'pre' ? '—' : String(r.game_no), 'num');
      R.cell(tr, r.score);
      for (const f of R.FORECASTERS) R.cell(tr, R.pct(r['p_' + f]), 'num');
      return tr;
    }));
  });

  dash.draw('stages-table', (tb) => {
    const d = dash.data('stages');
    if (d.status !== 'ok') { tb.replaceChildren(); return; }
    const g = ['rg', 'post', 'pre'];
    const rows = [...d.data].sort((a, b) => g.indexOf(a.group) - g.indexOf(b.group) || (a.stage < b.stage ? -1 : a.stage > b.stage ? 1 : 0)
      || R.FORECASTERS.indexOf(a.forecaster) - R.FORECASTERS.indexOf(b.forecaster));
    tb.replaceChildren(...rows.map((r) => {
      const tr = document.createElement('tr');
      tr.dataset.key = encodeURIComponent(r.key);
      R.cell(tr, r.group_label);
      R.cell(tr, r.stage);
      R.cell(tr, r.forecaster_label);
      R.cell(tr, R.b3(r.brier), 'num');
      R.cell(tr, R.format(r.matches, 'int'), 'num');
      return tr;
    }));
  });

  dash.draw('settings-table', (tb) => {
    const d = dash.data('settings');
    if (d.status !== 'ok') { tb.replaceChildren(); return; }
    const sel = R.setting();
    const table = tb.closest('table');
    if (table) for (const th of table.querySelectorAll('th[data-col]')) th.classList.toggle('rgx-sel', th.dataset.col === sel);
    const cfgs = ['blind', 'tuned_inputs', 'tuned_all', 'history_inputs', 'history_all'];
    const out = [];
    let group = null;
    for (const r of d.data) {
      if (r.group !== group) {
        group = r.group;
        const tr = document.createElement('tr');
        tr.className = 'rgx-group';
        const th = document.createElement('th');
        th.colSpan = 9;
        th.textContent = group;
        tr.append(th);
        out.push(tr);
      }
      const tr = document.createElement('tr');
      tr.dataset.key = encodeURIComponent(r.knob);
      R.cell(tr, r.meaning);
      for (const c of cfgs) {
        const v = r[c];
        R.cell(tr, v == null ? '—' : typeof v === 'number' ? d3.format('~g')(+v.toPrecision(4)) : String(v), 'num' + (c === sel ? ' rgx-sel' : ''));
      }
      R.cell(tr, r.data_estimate == null ? '—' : R.s3(r.data_estimate), 'num');
      R.cell(tr, r.data_se == null ? '—' : R.b3(r.data_se), 'num');
      R.cell(tr, r.unit || '', 'rgx-unit');
      out.push(tr);
    }
    tb.replaceChildren(...out);
  });

  dash.draw('ablation-table', (tb) => {
    const d = dash.data('ablation');
    if (d.status !== 'ok') { tb.replaceChildren(); return; }
    const knob = (v) => (v == null ? '—' : v === 0 ? '0' : R.s3(v));
    tb.replaceChildren(...d.data.map((r) => {
      const tr = document.createElement('tr');
      tr.dataset.key = encodeURIComponent(r.variant);
      if (r.variant === 'as_tuned') tr.className = 'rgx-sel';
      R.cell(tr, r.label);
      R.cell(tr, knob(r.clay), 'num');
      R.cell(tr, knob(r.serve), 'num');
      R.cell(tr, R.b3(r.brier_rg), 'num');
      R.cell(tr, r.diff_rg == null ? '—' : R.s3(r.diff_rg), 'num');
      R.cell(tr, r.lo_rg == null ? '—' : R.s3(r.lo_rg) + ' to ' + R.s3(r.hi_rg), 'num');
      R.cell(tr, R.pct(r.p_loss), 'num');
      R.cell(tr, R.b3(r.brier_post), 'num');
      R.cell(tr, r.diff_post == null ? '—' : R.s3(r.diff_post), 'num');
      return tr;
    }));
  });

  dash.draw('search-table', (tb) => {
    const d = dash.data('tuning');
    if (d.status !== 'ok') { tb.replaceChildren(); return; }
    const out = [];
    let run = null;
    let best = Infinity;
    for (const r of d.data) {
      if (r.run !== run) { run = r.run; best = Infinity; }
      if (r.brier_ours < best - 1e-9) {
        best = r.brier_ours;
        const tr = document.createElement('tr');
        tr.dataset.key = encodeURIComponent(r.run) + ',' + r.i;
        R.cell(tr, r.run);
        R.cell(tr, String(r.i), 'num');
        R.cell(tr, r.stage_label);
        R.cell(tr, r.changed);
        R.cell(tr, R.b3(r.brier_ours), 'num');
        R.cell(tr, R.b3(r.brier_kalshi), 'num');
        out.push(tr);
      }
    }
    tb.replaceChildren(...out);
  });

  dash.draw('tod-table', (tb) => {
    const d = dash.data('time_of_day');
    if (d.status !== 'ok') { tb.replaceChildren(); return; }
    tb.replaceChildren(...d.data.map((r) => {
      const tr = document.createElement('tr');
      tr.dataset.key = encodeURIComponent(r.event);
      R.cell(tr, r.date);
      R.cell(tr, r.tournament);
      R.cell(tr, r.surface || '—');
      R.cell(tr, R.format(r.local_hour, 'hour'), 'num');
      R.cell(tr, R.s3(r.serve_resid), 'num');
      R.cell(tr, R.format(r.serve_points, 'int'), 'num');
      R.cell(tr, R.s3(r.return_resid), 'num');
      R.cell(tr, R.format(r.return_points, 'int'), 'num');
      return tr;
    }));
  });

  dash.draw('lag-table', (tb) => {
    const d = dash.data('set_lag');
    if (d.status !== 'ok') { tb.replaceChildren(); return; }
    tb.replaceChildren(...d.data.map((r) => {
      const tr = document.createElement('tr');
      tr.dataset.key = encodeURIComponent(r.event) + ',' + r.set;
      R.cell(tr, r.date);
      R.cell(tr, r.opponent);
      R.cell(tr, String(r.set), 'num');
      R.cell(tr, R.format(r.lag_min, 'min'), 'num');
      R.cell(tr, R.format(r.lag_min_no_anchor, 'min'), 'num');
      R.cell(tr, r.next_set_games_seen == null ? '—' : String(r.next_set_games_seen), 'num');
      R.cell(tr, R.pct(r.p_kalshi_set_end), 'num');
      R.cell(tr, R.pct(r.p_kalshi_checkpoint), 'num');
      return tr;
    }));
  });

  // ---- print: open every folded part, then put them back --------------------------------------
  let opened = [];
  window.addEventListener('beforeprint', () => {
    opened = [...document.querySelectorAll('.rgx details:not([open])')];
    for (const d of opened) d.open = true;
  });
  window.addEventListener('afterprint', () => {
    for (const d of opened) d.open = false;
    opened = [];
  });
})();
