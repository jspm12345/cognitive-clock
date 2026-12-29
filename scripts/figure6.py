"""Render the two-threshold version of Figure 6 from the model outputs."""
from pathlib import Path
import argparse
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch


def render(directory, output):
    directory, output = Path(directory).resolve(), Path(output).resolve()
    repo = Path(__file__).resolve().parents[1]
    if directory.is_relative_to(repo) or output.is_relative_to(repo) or directory == output:
        raise ValueError("Use separate external input and output folders")
    if any((output/("Figure6."+ext)).exists() for ext in ("pdf", "png", "svg")):
        raise FileExistsError("Choose a new figure output location")
    output.mkdir(parents=True, exist_ok=True)
    from matplotlib.font_manager import fontManager
    installed = {entry.name for entry in fontManager.ttflist}
    font = next(k for k in ("Arial", "Liberation Sans", "DejaVu Sans") if k in installed)
    plt.rcParams.update({"svg.hashsalt": "CAG_Fig6", "pdf.fonttype": 42, "font.family": font,
                         "svg.fonttype": "none", "axes.unicode_minus": False})
    D = pd.read_csv(directory/"figure6.csv")
    tests = pd.read_csv(directory/"incremental.csv")
    keys = ["diagnosis", "key", "comparator"]
    if tests.duplicated(keys).any() or not tests.code.isin([0, 1, 2]).all():
        raise ValueError("Invalid joint model classifications")
    if D.duplicated(["diagnosis", "key"]).any():
        raise ValueError("Duplicated figure row")
    D["tested"] = D["key"] != "BBAG"
    for score in ("CAG", "MMSE", "battery"):
        D["R2_"+score] *= 100
    for score in ("MMSE", "battery"):
        flags = tests.loc[tests.comparator == score].set_index(["diagnosis","key"]).code
        D["fdr_"+score] = [flags.get((row.diagnosis,row.key), -1) == 2 for row in D.itertuples()]
    assert len(D) == 56 and set(D.diagnosis) == {'AD', 'FTD'}
    SERIES = [('CAG', 'CAG', 'o', '#2B73A5'), ('MMSE', 'MMSE deficit', 'D', '#CC79A7'), ('battery', 'Battery average', '^', '#E69F00')]
    MS = {'o': 5.6, 'D': 3.9, '^': 4.7}
    DX = {'AD': '#D95A00', 'FTD': '#185437'}
    INK, MUTED, GUIDE = '#1A1A1A', '#555555', '#E3E3E3'
    BG = {2:'#80B1E0', 1:'#D4EBFC', 0:'#FFFFFF', -1:'#FFFFFF'}
    CAT = tests.pivot(index=['diagnosis', 'key'], columns='comparator', values='code')
    CAT = CAT.reindex(pd.MultiIndex.from_frame(D[['diagnosis','key']])).fillna(-1).astype(int)
    CAT['row'] = CAT.max(axis=1)
    assert CAT.index.is_unique and set(CAT.index)==set(zip(D.diagnosis,D.key))
    assert (CAT['row']==CAT[['MMSE','battery']].max(axis=1)).all()
    NOMINAL_ROWS, NOMINAL_SYMBOLS, DOTS, CELLS = [], [], [], []

    RB, TB = (-0.23, 0.41), [-0.2, 0, 0.2]
    RR, TR = (0, 12.5), [0, 5, 10]
    assert D[['beta_CAG', 'beta_MMSE', 'beta_battery']].values.min() > RB[0] + .03 and D[['beta_CAG', 'beta_MMSE', 'beta_battery']].values.max() < RB[1] - .03
    assert D[['R2_CAG', 'R2_MMSE', 'R2_battery']].values.min() >= 0 and D[['R2_CAG', 'R2_MMSE', 'R2_battery']].values.max() < RR[1]

    order = D[D.diagnosis == 'AD'].sort_values('order')
    blocks = [(b, g.color.iloc[0], list(zip(g.key, g.label))) for b, g in order.groupby('family', sort=False)]
    ROWS = {(r.diagnosis, r.key): r for r in D.itertuples()}

    W, STEP, Y0 = 180.0, 4.4, 25.0
    ys, heads, yy = {}, [], Y0
    for b, col, members in blocks:
        heads.append((b, col, yy + STEP * .5))
        yy += STEP * .95
        for k, _ in members:
            ys[k] = yy + STEP * .5
            yy += STEP
        yy += STEP * .2
    YB = yy - STEP * .2 + .6
    HB = YB + 17.6
    H = HB + 1.0
    assert H <= 240

    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(H, 0))
    ax.axis('off')
    TEXT = []


    def text(x, y, s, fs, weight='normal', color=INK, ha='left', va='center'):
        t = ax.text(x, y, s, fontsize=fs, fontweight=weight, color=color, ha=ha, va=va)
        TEXT.append(t)
        return t


    def tw(s, fs, weight='normal'):
        t = ax.text(0, 0, s, fontsize=fs, fontweight=weight)
        e = t.get_window_extent(fig.canvas.get_renderer())
        t.remove()
        return e.width / fig.dpi * 25.4


    def mark(x, y, mk, col, ms, z=4, mec='white', mew=.5):
        ax.plot([x], [y], marker=mk, ms=ms, mfc=col, mec=mec, mew=mew, ls='none', zorder=z, clip_on=False)

    MX, MY, MW, HEAD = .6, 1.0, W - 1.2, 6.0
    ax.add_patch(FancyBboxPatch((MX, MY), MW, HB - MY, boxstyle='round,pad=0,rounding_size=.3', fc='none', ec='#C7C7C7', lw=.65, zorder=-1))
    ax.add_patch(Rectangle((MX + .2, MY + .2), MW - .4, HEAD - .2, fc='#F8F8F8', ec='none', zorder=-2))

    text(2.0, 4.2, 'CAG, the MMSE deficit and the battery average: associations with biological measures', 8.4, 'bold')
    widths = [3.4 + tw(lab, 7.2) for _, lab, _, _ in SERIES]
    pos = W - 2.0 - sum(widths) - 4.5 * (len(SERIES) - 1)
    lx=2.0
    for level, label in [(2,'FDR-adjusted P < 0.05'),(1,'Nominal only (P < 0.05)'),(0,'No CAG advantage')]:
        ax.add_patch(Rectangle((lx,8.48),4.25,2.24,fc=BG[level],ec='#A1B0BF' if level==0 else 'none',lw=.45))
        text(lx+5.5,9.6,label,7.2)
        lx+=5.5+tw(label,7.2)+4.1
    assert pos - lx + 4.1 > 0
    assert lx<pos
    for (_, lab, mk, col), a in zip(SERIES, widths):
        mark(pos + 1.1, 9.6, mk, col, MS[mk])
        text(pos + 3.4, 9.6, lab, 7.2)
        pos += a + 4.5

    XL = 5.4
    L = XL + max([tw(b, 7.4, 'bold') for b, _, _ in blocks] + [tw(lab, 7.2) for *_, fs in blocks for _, lab in fs]) + 2.2
    for b, col, yh in heads:
        ax.plot([2.0, 4.4], [yh, yh], color=col, lw=2.2, solid_capstyle='butt')
        text(XL, yh, b, 7.4, 'bold', col)
    for b, col, members in blocks:
        for k, lab in members:
            text(XL, ys[k], lab, 7.2)

    GDX, GBR, WR, GV, WV = 4.5, 3.0, 24.0, 1.6, 7.6
    WB = ((W - 2.0 - L) - GDX) / 2 - GBR - WR - GV - WV
    PLOTTED, SYMBOLS, FDR_ROWS = [], [], []
    letters = iter('abcd')
    cur = L
    for g in ['AD', 'FTD']:
        lb = cur
        lr = lb + WB + GBR
        lv = lr + WR + GV
        right = lv + WV
        xb = lambda v, lb=lb: lb + (v - RB[0]) / (RB[1] - RB[0]) * WB
        xr = lambda v, lr=lr: lr + (v - RR[0]) / (RR[1] - RR[0]) * WR
        ib = lambda x, lb=lb: RB[0] + (x - lb) / WB * (RB[1] - RB[0])
        ir = lambda x, lr=lr: RR[0] + (x - lr) / WR * (RR[1] - RR[0])

        text((lb + right) / 2, 14.6, g, 9.0, 'bold', DX[g], ha='center')
        ax.plot([lb, right], [17.0, 17.0], color=DX[g], lw=.9)
        for left, aw, tit in [(lb, WB, 'Standardized β'), (lr, WR, 'Added R² (%)')]:
            le = next(letters)
            a1, a2 = tw(le + '  ', 8.2, 'bold'), tw(tit, 7.2, 'bold')
            x0 = left + aw / 2 - (a1 + a2) / 2
            text(x0, 21.0, le, 8.2, 'bold')
            text(x0 + a1, 21.0, tit, 7.2, 'bold', MUTED)
        text(lv + WV / 2, 21.0, 'CAG >', 6.8, 'bold', MUTED, ha='center')


        for k, yk in ys.items():
            entry = CAT.loc[g, k]
            code = int(entry['row'])
            top = yk - STEP * .46
            ht = STEP * .92
            if code>0:
                ax.add_patch(Rectangle((lb-1., top), lv-.30-(lb-1.), ht, fc=BG[code], ec='none', zorder=0))
                (FDR_ROWS if code==2 else NOMINAL_ROWS).append((g,k))
            for comp, start, end in [('MMSE',lv-.04,lv+WV*.50),('battery',lv+WV*.50,right+.04)]:
                state=int(entry[comp])
                if state>0:
                    ax.add_patch(Rectangle((start,top),end-start,ht,fc=BG[state],ec='none',zorder=0))
                if state>=0:
                    CELLS.append((g,k,comp,state))

        for t in [-0.1, 0.1, 0.3, 0.4] + TB:
            if abs(t) > 1e-9:
                ax.plot([xb(t)] * 2, [Y0, YB], color=GUIDE, lw=.4, zorder=1)
        ax.plot([xb(0)] * 2, [Y0, YB], color='#7A7A7A', lw=.7, ls=(0, (2, 2)), zorder=1.5)
        for t in TR[1:]:
            ax.plot([xr(t)] * 2, [Y0, YB], color=GUIDE, lw=.4, zorder=1)
        ax.plot([xr(0)] * 2, [Y0, YB], color='#9A9A9A', lw=.6, zorder=1.5)
        for left, aw, ticks, f in [(lb, WB, TB, xb), (lr, WR, TR, xr)]:
            ax.plot([left, left + aw], [YB, YB], color='#9A9A9A', lw=.6)
            for t in ticks:
                ax.plot([f(t)] * 2, [YB, YB + .8], color='#9A9A9A', lw=.6)
                text(f(t), YB + 2.6, ('%g' % t).replace('-', '−'), 7.0, ha='center')

        for k, yk in ys.items():
            r = ROWS[g, k]
            ax.plot([lb, lb + WB], [yk, yk], color='#D0D0D0', lw=.35, zorder=1.2)
            for s, _, mk, col in SERIES:
                v = getattr(r, 'beta_' + s)
                x = xb(v)
                mark(x, yk, mk, col, MS[mk], z=3 if s == 'CAG' else 4)
                PLOTTED.append((g, k, 'beta_' + s, ib(x)))
            for s, hh, dy, col in [('CAG', 1.55, -.78, SERIES[0][3]), ('MMSE', .78, .50, SERIES[1][3]), ('battery', .78, 1.34, SERIES[2][3])]:
                v = getattr(r, 'R2_' + s)
                x1 = xr(v)
                ax.add_patch(Rectangle((xr(0), yk + dy - hh / 2), x1 - xr(0), hh, fc=col, ec='none', zorder=3))
                PLOTTED.append((g, k, 'R2_' + s, ir(x1)))
            for s, xs, mk, col in [('MMSE', lv + WV * .27, 'D', SERIES[1][3]), ('battery', lv + WV * .73, '^', SERIES[2][3])]:
                if getattr(r, 'fdr_' + s):
                    mark(xs, yk, mk, col, MS[mk] * 1.05)
                    SYMBOLS.append((g, k, s))
                elif CAT.loc[(g,k),s]==1:
                    mark(xs,yk,mk,'white',MS[mk]*1.08,mec='#B34380' if mk=='D' else '#B27600',mew=.9)
                    NOMINAL_SYMBOLS.append((g,k,s))
                elif r.tested:
                    mark(xs, yk, 'o', '#B2B6BC', 1.6, mec='none', mew=0)
                    DOTS.append((g,k,s))
        cur = right + GDX
    assert cur - GDX <= W - 1.4, cur

    for i, (s, c) in enumerate([
            ('Under ‘CAG >’, a diamond (MMSE deficit) or triangle (battery average) marks a joint model in which only CAG explained significant additional variance.', INK),
            ('Filled symbols meet the FDR threshold. Open symbols meet only the nominal threshold. Grey dots indicate no CAG advantage. Row shading follows the stronger result.', INK),
            ('Models adjust for age, sex, education and site. Bars follow the order in the key. † Sign inverted. ‡ Includes the MMSE and was not tested.', MUTED)]):
        text(2.0, YB + 7.6 + i * 3.6, s, 6.6, color=c)

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    outside = [t.get_text() for t in TEXT if (lambda e: e.x0 < 0 or e.y0 < 0 or e.x1 > fig.bbox.width or e.y1 > fig.bbox.height)(t.get_window_extent(rend))]
    assert not outside, outside
    mm = lambda e: (e.x0 / fig.dpi * 25.4, H - e.y1 / fig.dpi * 25.4, e.x1 / fig.dpi * 25.4, H - e.y0 / fig.dpi * 25.4)
    outside_frame = [t.get_text() for t in TEXT if (lambda b: b[0] < MX + .3 or b[1] < MY + .3 or b[2] > MX + MW - .3 or b[3] > HB - .3)(mm(t.get_window_extent(rend)))]
    assert not outside_frame, outside_frame
    bt = mm(TEXT[0].get_window_extent(rend))
    assert MY + .2 < bt[1] and bt[3] < MY + HEAD, bt
    assert min(t.get_fontsize() for t in TEXT) >= 6.5
    assert len(PLOTTED) == 56 * 6
    for g, k, c, v in PLOTTED:
        assert abs(v - getattr(ROWS[g, k], c)) < 1e-9, (g, k, c, v)
    expected = {(r.diagnosis, r.key, s) for r in D.itertuples() for s in ['MMSE', 'battery'] if getattr(r, 'fdr_' + s)}
    assert set(SYMBOLS) == expected
    assert set(FDR_ROWS) == {(g, k) for g, k, _ in expected}
    assert not D.loc[~D.tested, ['fdr_MMSE', 'fdr_battery']].values.any()

    def codes(n):
        return set(map(tuple,tests.loc[tests.code.eq(n),['diagnosis','key','comparator']].values))
    assert len(CELLS)==108 and set(CELLS)==set(map(tuple, tests[['diagnosis','key','comparator','code']].values))
    assert codes(2)==set(SYMBOLS) and codes(1)==set(NOMINAL_SYMBOLS)
    assert codes(0)==set(DOTS)
    assert set(NOMINAL_ROWS) == {(g,k) for g,k,_ in NOMINAL_SYMBOLS} - set(FDR_ROWS)

    fig.savefig(output/"Figure6.pdf", facecolor="white", metadata={"Title":"Figure 6 | CAG and biological measures"})
    fig.savefig(output/"Figure6.png", dpi=600, facecolor="white")
    fig.savefig(output/"Figure6.svg", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.results, args.output)
