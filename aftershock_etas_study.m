function aftershock_etas_study(mode)
% AFTERSHOCK_ETAS_STUDY  How does an incomplete earthquake catalog affect
% Hawkes (ETAS) aftershock forecasts? Controlled experiment: quakes are removed
% from a real catalog by a simulated post-mainshock detection loss, the model is
% refit, and its forecasts are scored against the complete catalog.
%   aftershock_etas_study('smoke')  short end-to-end check (run first)
%   aftershock_etas_study           main analysis
% Needs only this file and socal_M25_2010_2025.csv. No toolboxes.
% Safe to stop and re-run: finished fits are reloaded if settings are unchanged.
if nargin < 1, mode = 'quick'; end
if ~any(strcmp(mode, {'smoke','quick'})), error('mode must be ''smoke'' or ''quick'''); end
t00 = tic;
cfg.file = 'socal_M25_2010_2025.csv';
cfg.box  = [32.0 36.5 -121.0 -114.0];    % latMin latMax lonMin lonMax
cfg.M0 = 2.5;  cfg.edgeKm = 50;  cfg.Dmax = 100;
cfg.s = 0.10;  cfg.Mtrig = 4.0;  cfg.riseRef = 3.5;  cfg.thr = cfg.M0;
cfg.hist = datenum(2010,1,1);            % events from here can act as parents
cfg.nBoot = 2000;                        % resamples of forecast errors (no refits)
cfg.fitStart = datenum(2014,1,1);
if strcmp(mode,'smoke')
    cfg.trainEnd = datenum(2016,1,1); cfg.testEnd = datenum(2018,1,1);
    A = 0.5; tau = 2; thr = 3.0; cfg.nRep = 1; cfg.maxIt = 80;
else
    cfg.trainEnd = datenum(2018,1,1); cfg.testEnd = datenum(2022,1,1); % has Ridgecrest
    A = [0.25 0.5 0.75 1.0]; tau = [2 5]; thr = [3.0 3.5]; cfg.nRep = 3; cfg.maxIt = 100;
end
% Conditions: [A tau threshold]. Row 1 is always the complete catalog.
cond = [0 0 cfg.M0];
for b = tau, for a = A, cond(end+1,:) = [a b cfg.M0]; end, end %#ok<AGROW>
for h = thr, cond(end+1,:) = [0 0 h]; end %#ok<AGROW>
nC = size(cond,1);

if exist(cfg.file,'file') ~= 2, error('%s not found in the current folder.', cfg.file); end
C = loadCatalog(cfg);
B = geometry(cfg);
Ta = cfg.fitStart - cfg.hist;  Tb = cfg.trainEnd - cfg.hist;  Te = cfg.testEnd - cfg.hist;
chk(all(diff(C.t) >= 0), 'catalog is in time order');
chk(B.Rg(1) > B.G(1) && B.Rg(2) < B.G(2) && B.Rg(3) > B.G(3) && B.Rg(4) < B.G(4), ...
    'scoring area lies inside the study box');
fprintf('[%s] %d events. Fit days %.0f-%.0f, test days %.0f-%.0f. %d conditions.\n', ...
    mode, numel(C.t), Ta, Tb, Tb, Te, nC);

nW = floor((Te - Tb)/7); nD = 7*nW;
names = {'pctMissing','bias1','bias7','rmse1','rmse7','mae7','dev1','dev7','logLik1', ...
    'bias7_completeParams','trainLLperEvent','nTrain','tier','nAtBound','maxGrad','seconds'};
nM = numel(names);
R = nan(nC, cfg.nRep, nM); Q = nan(nC, cfg.nRep, 7);
P1 = nan(nC, cfg.nRep, nD); P7 = nan(nC, cfg.nRep, nW);
sig = [sprintf('%.6g,', cfg.box, cfg.M0, cfg.edgeKm, cfg.Dmax, cfg.s, cfg.Mtrig, cfg.riseRef, ...
    Ta, Tb, Te, cfg.nRep, cfg.maxIt, cond) sprintf('%d,%.4f,%.4f', numel(C.t), sum(C.m), sum(C.t))];
ck = sprintf('ckpt_v3_%s.mat', mode);
if exist(ck,'file') == 2
    S = load(ck);
    if isfield(S,'sig') && strcmp(S.sig, sig)
        R = S.R; Q = S.Q; P1 = S.P1; P7 = S.P7; fprintf('Resuming from %s.\n', ck);
    else
        fprintf('Old checkpoint has different settings; ignoring it.\n');
    end
end

inR = inRect(C.x, C.y, B.Rg); tC = C.t(inR);
o1 = countIn(tC, Tb+(0:nD-1)', Tb+(1:nD)');
o7 = sum(reshape(o1, 7, nW), 1)';
chk(sum(o1) == sum(o7) && sum(o1) > 0, 'daily and weekly true counts agree');

for ci = 1:nC
    fixedCase = cond(ci,1) == 0;          % nothing random: one run is enough
    for r = 1:cfg.nRep
        if ~isnan(R(ci,r,1)), continue; end
        if fixedCase && r > 1
            R(ci,r,:) = R(ci,1,:); Q(ci,r,:) = Q(ci,1,:);
            P1(ci,r,:) = P1(ci,1,:); P7(ci,r,:) = P7(ci,1,:); continue;
        end
        t0 = tic;
        try
            cf = cfg; cf.thr = cond(ci,3);
            P = prepare(C, B, cf, cond(ci,1), max(cond(ci,2),1), r, Ta, Tb);
            q0 = []; if ci > 1, q0 = reshape(Q(1,1,:),1,7); end
            [q, info] = robustFit(P, cf, q0, []);
            [p1, p7] = score(q, P, B, cf, Tb, nW);
            if ~all(isfinite([q(:); p1; p7])) || any([p1; p7] < 0), error('invalid forecast values'); end
            if ci == 1, p7c = p7; else, [~, p7c] = score(q0, P, B, cf, Tb, nW); end
            miss = 100*(1 - numel(P.obs.t(P.obs.t >= Ta))/sum(C.t >= Ta));
            R(ci,r,:) = [miss, sum(p1)/sum(o1), sum(p7)/sum(o7), sqrt(mean((p1-o1).^2)), ...
                sqrt(mean((p7-o7).^2)), mean(abs(p7-o7)), pdev(o1,p1), pdev(o7,p7), ...
                sum(logLik(o1,p1)), sum(p7c)/sum(o7), -info.nll/P.nTarget, P.nTarget, ...
                info.tier, info.nAtBound, info.gmax, toc(t0)];
            Q(ci,r,:) = q; P1(ci,r,:) = p1; P7(ci,r,:) = p7;
            save(ck, 'R','Q','P1','P7','sig','-v7');
            fprintf('%-22s rep=%d missing=%4.1f%% bias7=%.3f LL=%.1f p=%.3f tier=%d grad=%.2g %.0fs\n', ...
                label(cond(ci,:),cfg), r, miss, R(ci,r,3), R(ci,r,9), q(5), info.tier, info.gmax, R(ci,r,16));
        catch err
            fprintf('%-22s rep=%d FAILED: %s\n', label(cond(ci,:),cfg), r, err.message);
            if ci == 1, error('The complete-catalog fit failed, so there is nothing to compare with.'); end
        end
        flush();
    end
end

% ---------- results file ----------
fn = sprintf('results_%s.csv', mode);
fid = fopen(fn, 'w');
if fid < 0, error('Cannot write %s. Close it in Excel/Numbers and run again.', fn); end
fprintf(fid, 'A,tau,threshold,rep,%s,mu,K,alpha,c,p,d_km,gamma\n', strjoin(names, ','));
for ci = 1:nC
    for r = 1:cfg.nRep
        q = reshape(Q(ci,r,:),1,7);
        fprintf(fid, '%g,%g,%g,%d', cond(ci,:), r);
        fprintf(fid, ',%.6g', [reshape(R(ci,r,:),1,nM) exp(q(1:2)) q(3) exp(q(4)) q(5) exp(q(6:7))]);
        fprintf(fid, '\n');
    end
end
fclose(fid);

% ---------- paired block bootstrap of held-out forecasts (4-week blocks) ----------
blk = ceil((1:nW)'/4); nB = blk(end); s = 12345;
wk = @(v) accumarray(blk, sum(reshape(v,7,nW),1)', [nB 1]);
bo = accumarray(blk, o7, [nB 1]);
bp = nan(nB,nC,cfg.nRep); bl = bp;
for ci = 1:nC
    for r = 1:cfg.nRep
        bp(:,ci,r) = accumarray(blk, reshape(P7(ci,r,:),nW,1), [nB 1]);
        bl(:,ci,r) = wk(logLik(o1, reshape(P1(ci,r,:),nD,1)));
    end
end
DB = nan(cfg.nBoot,nC); DL = DB;
for b = 1:cfg.nBoot
    [w, s] = drawCounts(nB, s);
    s = mod(16807*s, 2147483647); r = min(cfg.nRep, floor(s/2147483647*cfg.nRep)+1);
    n = max(sum(w.*bo), 1);
    DB(b,:) = (w'*(bp(:,:,r) - bp(:,ones(1,nC),r)))/n;
    DL(b,:) = (w'*(bl(:,:,r) - bl(:,ones(1,nC),r)))/n;
end

m = nan(nC,nM); T = nan(nC,6);
fprintf('\n=== EFFECT OF AN INCOMPLETE CATALOG ===\n');
fprintf('Scored against the complete catalog: %d test earthquakes, mean of %d sensor draw(s).\n', sum(o1), cfg.nRep);
fprintf('%-22s %7s %6s %6s %7s %8s   %-26s %-26s %s\n', 'condition','missing','bias1','bias7','RMSE7', ...
    'logLik','change bias7 [95%]','change LL/quake [95%]','tier');
for ci = 1:nC
    for k = 1:nM, v = R(ci,:,k); v = v(~isnan(v)); if ~isempty(v), m(ci,k) = mean(v); end, end
    T(ci,:) = [m(ci,3)-m(1,3), pct(DB(:,ci),2.5), pct(DB(:,ci),97.5), ...
        (m(ci,9)-m(1,9))/sum(o1), pct(DL(:,ci),2.5), pct(DL(:,ci),97.5)];
    fprintf('%-22s %6.1f%% %6.3f %6.3f %7.2f %8.1f   %+.3f [%+.3f, %+.3f]    %+.3f [%+.3f, %+.3f]    %d\n', ...
        label(cond(ci,:),cfg), m(ci,1), m(ci,2), m(ci,3), m(ci,5), m(ci,9), T(ci,:), max(R(ci,:,13)));
end
rate = sum(tC >= Ta & tC < Tb)/(Tb - Ta);
pp1 = rate*ones(nD,1); pp7 = 7*rate*ones(nW,1);
fprintf('%-22s %7s %6.3f %6.3f %7.2f %8.1f   (constant-rate baseline)\n', 'Poisson', '-', ...
    sum(pp1)/sum(o1), sum(pp7)/sum(o7), sqrt(mean((pp7-o7).^2)), sum(logLik(o1,pp1)));
fprintf('bias = forecast/actual (1 is perfect). logLik = daily-count Poisson score (higher is better).\n');

fprintf('\n=== WHY: bias7 split into its two causes ===\n');
fprintf('%-22s %10s %18s %12s\n', 'condition', 'complete', '+missing history', '+refit model');
for ci = find(cond(:,1) > 0)'
    fprintf('%-22s %10.3f %18.3f %12.3f\n', label(cond(ci,:),cfg), m(1,3), m(ci,10), m(ci,3));
end

try
    charts(cond, m, T, P7, o7, Q, mode, cfg);
    fprintf('\nSaved 4 charts: fig1 to fig4 _%s.png\n', mode);
catch err
    fprintf('Charts skipped: %s\n', err.message);
end
fprintf('\nDone in %.1f min. Numbers saved in %s\n', toc(t00)/60, fn);
end

% ======================================================================
function chk(ok, what)
if ok, fprintf('  check ok: %s\n', what); else, error('CHECK FAILED: %s', what); end
end

function s = label(c, cfg)
if c(1) > 0, s = sprintf('loss A=%.2f tau=%g', c(1), c(2));
elseif c(3) > cfg.M0, s = sprintf('only M>=%.1f', c(3));
else, s = 'complete'; end
end

function charts(cond, m, T, P7, o7, Q, mode, cfg)
col = [.10 .35 .65; .85 .40 .10]; taus = unique(cond(cond(:,1)>0,2))';
f = figure('Color','w','Position',[60 60 1050 430]);
yl = {'Change in 7-day forecast/actual ratio','Change in log-likelihood per quake'};
tt = {'Forecasts shrink as quakes go missing','Forecast skill gets worse'};
for k = 1:2
    subplot(1,2,k); hold on; hh = []; lg = {};
    for j = 1:numel(taus)
        i = [1; find(cond(:,1)>0 & cond(:,2)==taus(j))]; o = 3*(k-1);
        for v = i', plot(m(v,[1 1]), T(v,o+(2:3)), '-','Color',col(j,:),'LineWidth',1); end   % 95% interval
        hh(end+1) = plot(m(i,1), T(i,o+1), 'o-','Color',col(j,:),'MarkerFaceColor',col(j,:),'LineWidth',1.8); %#ok<AGROW>
        lg{end+1} = sprintf('recovery time %g days', taus(j)); %#ok<AGROW>
    end
    grid on; xlabel('Earthquakes missing from catalog (%)'); ylabel(yl{k}); title(tt{k});
    legend(hh, lg, 'Location','southwest');
end
lightTheme(f); print(f, ['fig1_effect_' mode '.png'], '-dpng','-r150');

w = find(cond(:,1)>0 & cond(:,2)==taus(1)); w = w(end); nW = numel(o7);
a = reshape(P7(1,1,:),nW,1); b = reshape(P7(w,1,:),nW,1);
f = figure('Color','w','Position',[80 80 560 520]); hold on;
top = 1.3*max([o7; a; b]) + 1;
plot([1 top],[1 top],'--','Color',[.5 .5 .5]);
h1 = plot(o7+1, a+1, 'o','Color',col(1,:)); h2 = plot(o7+1, b+1, 'x','Color',col(2,:));
set(gca,'XScale','log','YScale','log'); xlim([1 top]); ylim([1 top]); grid on;
xlabel('Actual weekly count + 1'); ylabel('Forecast weekly count + 1'); title('Forecast vs. actual (dashed = perfect)');
legend([h1 h2], {'complete catalog', label(cond(w,:),cfg)}, 'Location','northwest');
lightTheme(f); print(f, ['fig2_pred_vs_obs_' mode '.png'], '-dpng','-r150');

f = figure('Color','w','Position',[100 100 1000 420]); hold on;
yr = 2018; if strcmp(mode,'smoke'), yr = 2016; end
x = yr + (0:nW-1)'*7/365.25;
h = [plot(x,o7+1,'Color',[.6 .6 .6],'LineWidth',2) plot(x,a+1,'Color',col(1,:),'LineWidth',1.3) ...
     plot(x,b+1,'Color',col(2,:),'LineWidth',1.3)];
set(gca,'YScale','log'); grid on; xlabel('Year'); ylabel('Weekly quakes + 1');
title('Weekly forecasts through the test period');
legend(h, {'actual','complete catalog', label(cond(w,:),cfg)}, 'Location','northwest');
lightTheme(f); print(f, ['fig3_timeline_' mode '.png'], '-dpng','-r150');

f = figure('Color','w','Position',[120 120 900 560]);
nm = {'K (productivity)','alpha (magnitude effect)','p (decay)','mu (background/day)'}; id = [2 3 5 1];
for k = 1:4
    subplot(2,2,k); hold on;
    for j = 1:numel(taus)
        i = [1; find(cond(:,1)>0 & cond(:,2)==taus(j))]; v = mean(Q(i,:,id(k)),2);
        if id(k) <= 2, v = exp(v); end
        plot(m(i,1), v, 'o-','Color',col(j,:),'MarkerFaceColor',col(j,:),'LineWidth',1.5);
    end
    grid on; title(nm{k}); xlabel('Missing (%)');
end
lightTheme(f); print(f, ['fig4_parameters_' mode '.png'], '-dpng','-r150');
end

function C = loadCatalog(cfg)
fid = fopen(cfg.file, 'r');
if fid < 0, error('Cannot open %s.', cfg.file); end
h = fgetl(fid); dl = ',';
if any(h == char(9)), dl = char(9); end       % accepts comma or tab files
hdr = strrep(strsplit(strtrim(h), dl), '"', '');
if double(hdr{1}(1)) > 127, hdr{1} = hdr{1}(end-3:end); end   % byte-order mark
need = {'time','latitude','longitude','mag'};
if numel(hdr) < 5 || ~all(ismember(need, hdr(1:5)))
    fclose(fid); error('Expected a USGS CSV with time,latitude,longitude,depth,mag first.');
end
col = cellfun(@(n) find(strcmp(hdr, n), 1), need);
V = zeros(100000, 4); n = 0;
while true
    s = fgetl(fid);
    if ~ischar(s), break; end
    if isempty(strfind(s, 'earthquake')), continue; end
    f = strsplit(s, dl, 'CollapseDelimiters', false);
    a = sscanf(f{col(1)}, '%d-%d-%dT%d:%d:%f');
    v = [str2double(f{col(2)}) str2double(f{col(3)}) str2double(f{col(4)})];
    if numel(a) ~= 6 || any(isnan(v)), continue; end
    n = n + 1;
    V(n,:) = [datenum(a(1),a(2),a(3),a(4),a(5),a(6)) v];
end
fclose(fid);
V = unique(V(1:n,:), 'rows');              % drops exact duplicates
keep = V(:,2) >= cfg.box(1) & V(:,2) <= cfg.box(2) & V(:,3) >= cfg.box(3) & ...
       V(:,3) <= cfg.box(4) & V(:,4) >= cfg.M0 - 1e-9 & ...
       V(:,1) >= cfg.hist & V(:,1) < cfg.testEnd;
V = sortrows(V(keep,:), 1);
if size(V,1) < 200, error('Only %d usable events; check the file and box.', size(V,1)); end
lat0 = mean(cfg.box(1:2)); lon0 = mean(cfg.box(3:4));
C.t = V(:,1) - cfg.hist;
C.x = (V(:,3) - lon0) * 111.32 * cos(lat0*pi/180);
C.y = (V(:,2) - lat0) * 110.57;
C.m = V(:,4);
end

function B = geometry(cfg)
lat0 = mean(cfg.box(1:2)); lon0 = mean(cfg.box(3:4)); k = 111.32*cos(lat0*pi/180);
B.G = [(cfg.box(3)-lon0)*k, (cfg.box(4)-lon0)*k, (cfg.box(1)-lat0)*110.57, (cfg.box(2)-lat0)*110.57];
e = cfg.edgeKm;
B.Rg = B.G + [e -e e -e];
end

function in = inRect(x, y, R)
in = x >= R(1) & x <= R(2) & y >= R(3) & y <= R(4);
end

function [W, T] = rays(x, y, R, na, Dmax)
% Ray entry (W) and exit (T) distances from each point to a rectangle, capped at Dmax.
th = ((0:na-1) + 0.5) * 2*pi/na;
cs = cos(th); sn = sin(th);
x1 = bsxfun(@rdivide, R(1)-x, cs); x2 = bsxfun(@rdivide, R(2)-x, cs);
y1 = bsxfun(@rdivide, R(3)-y, sn); y2 = bsxfun(@rdivide, R(4)-y, sn);
W = max(max(min(x1,x2), min(y1,y2)), 0);
T = min(max(x1,x2), max(y1,y2));
T = min(max(T, W), Dmax);
W = min(W, Dmax);
end

function obs = observe(C, cfg, A, tau, rep)
% Detection falls after mainshocks. With A = 0 every event is kept.
n = numel(C.t);
rise = zeros(n,1);
for j = find(C.m >= cfg.Mtrig)'
    dt = C.t - C.t(j);
    a = dt > 0;
    rise(a) = max(rise(a), A * max(C.m(j)-cfg.riseRef, 0) * exp(-dt(a)/tau));
end
lg = @(z) 1 ./ (1 + exp(-z));
pDet = lg((C.m - cfg.M0 - rise)/cfg.s) ./ lg((C.m - cfg.M0)/cfg.s);
u = uniforms(n, rep);                    % same draws for every A: paired
keep = u < pDet & C.m >= cfg.thr - 1e-9;
obs.t = C.t(keep); obs.x = C.x(keep); obs.y = C.y(keep); obs.m = C.m(keep);
end

function u = uniforms(n, seed)
% Small portable generator so MATLAB and Octave give identical sensor draws.
u = zeros(n,1); s = mod(seed*7919 + 104729, 2147483647);
for i = 1:n
    s = mod(16807*s, 2147483647);
    u(i) = s / 2147483647;
end
end

function [w, s] = drawCounts(n, s)
u = zeros(n,1);
for i = 1:n
    s = mod(16807*s, 2147483647); u(i) = s / 2147483647;
end
w = accumarray(min(n, floor(u*n)+1), 1, [n 1]);
end

function main = decluster(O, idx)
% Gardner-Knopoff window declustering, used only to build the background map.
t = O.t(idx); x = O.x(idx); y = O.y(idx); m = O.m(idx);
main = true(numel(t),1);
[~, order] = sort(m, 'descend');
for i = order'
    if ~main(i), continue; end
    L = 10^(0.1238*m(i) + 0.983);
    if m(i) < 6.5, W = 10^(0.5409*m(i) - 0.547); else, W = 10^(0.032*m(i) + 2.7389); end
    hit = t > t(i) & t <= t(i) + W & (x-x(i)).^2 + (y-y(i)).^2 <= L^2 & m <= m(i);
    main(hit) = false;
end
end

function P = prepare(C, B, cfg, A, tau, rep, Ta, Tb)
% Everything that does not depend on the parameters is computed once here.
O = observe(C, cfg, A, tau, rep);
tr = find(O.t < Tb);
O2.t = O.t(tr); O2.x = O.x(tr); O2.y = O.y(tr); O2.m = O.m(tr);
n = numel(tr);
tgt = find(O2.t >= Ta);
if numel(tgt) < 50, error('Too few training events (%d).', numel(tgt)); end

% Spatial background: adaptive kernel map of declustered training events
main = decluster(O, tr);
bx = O2.x(main); by = O2.y(main); nb = numel(bx);
h = zeros(nb,1);
for j = 1:nb
    d = sort((bx-bx(j)).^2 + (by-by(j)).^2);
    h(j) = max(sqrt(d(min(7,nb))), 5);
end
erfx = @(a,b,x0,h) 0.5*(erf((b-x0)./(sqrt(2)*h)) - erf((a-x0)./(sqrt(2)*h)));
massG = erfx(B.G(1),B.G(2),bx,h) .* erfx(B.G(3),B.G(4),by,h);
massR = erfx(B.Rg(1),B.Rg(2),bx,h) .* erfx(B.Rg(3),B.Rg(4),by,h);
areaG = (B.G(2)-B.G(1))*(B.G(4)-B.G(3));
areaR = (B.Rg(2)-B.Rg(1))*(B.Rg(4)-B.Rg(3));
wk = 1 ./ massG;                        % each kernel integrates to 1 inside the box
own = zeros(n,1); own(main) = 1:nb;
u = zeros(numel(tgt),1);
for k = 1:numel(tgt)
    i = tgt(k);
    v = wk .* exp(-((O2.x(i)-bx).^2 + (O2.y(i)-by).^2) ./ (2*h.^2)) ./ (2*pi*h.^2);
    cnt = nb;
    if own(i) > 0, v(own(i)) = 0; cnt = nb - 1; end     % leave-one-out
    u(k) = 0.95*sum(v)/cnt + 0.05/areaG;
end
P.bgFracRg = 0.95*sum(wk.*massR)/nb + 0.05*areaR/areaG;

% Parent-child pairs closer than Dmax
I = cell(numel(tgt),1); J = I; DT = I; R2 = I;
for k = 1:numel(tgt)
    i = tgt(k);
    r2 = (O2.x(1:i-1)-O2.x(i)).^2 + (O2.y(1:i-1)-O2.y(i)).^2;
    dt = O2.t(i) - O2.t(1:i-1);
    j = find(r2 <= cfg.Dmax^2 & dt > 0);
    I{k} = k*ones(numel(j),1); J{k} = j; DT{k} = dt(j); R2{k} = r2(j);
end
P.I = vertcat(I{:}); J = vertcat(J{:}); P.J = J;
P.dt = vertcat(DT{:}); P.r2 = vertcat(R2{:});
P.dm = O2.m - cfg.M0; P.tj = O2.t; P.n = n;
P.tTgt = O2.t(tgt); P.u = u; P.nTarget = numel(tgt);
[~, P.T] = rays(O2.x, O2.y, B.G, 48, cfg.Dmax);
P.obs = O;
[P.fW, P.fT] = rays(O.x, O.y, B.Rg, 120, cfg.Dmax);
P = setBlocks(P, [Ta Tb], 1);
end

function P = setBlocks(P, edges, w)
P.edges = edges(:)'; P.wb = w(:);
b = ones(P.nTarget,1);
for k = 2:numel(edges)-1
    b(P.tTgt >= edges(k)) = k;
end
P.wi = P.wb(b);
end

function [f, g] = nllGrad(q, P)
mu = exp(q(1)); K = exp(q(2)); a = q(3); c = exp(q(4)); p = q(5); d = exp(q(6)); gm = exp(q(7));
ln10 = log(10); d2 = d^2;
prod = K * exp(a*ln10*P.dm);
ldt = log(P.dt + c);
sp = gm/(pi*d2) * exp(-(1+gm)*log1p(P.r2/d2));
phi = prod(P.J) .* exp(-p*ldt) .* sp;
nt = P.nTarget;
trig = accumarray(P.I, phi, [nt 1]);
lam = mu*P.u + trig;

% spatial mass of each parent's kernel inside the box
z = (P.T.^2)/d2; L = log1p(z); tail = exp(-gm*L);
fin = mean(1 - tail, 2);
dFd = mean(-2*gm * z .* tail ./ (1+z), 2);
dFg = mean(gm * L .* tail, 2);

% time integral of each parent over each block, weighted
S = zeros(P.n,1); Sc = S; Sp = S; h = 1e-5; bgT = 0;
for k = 1:numel(P.wb)
    wk = P.wb(k);
    bgT = bgT + wk*(P.edges(k+1) - P.edges(k));
    if wk == 0, continue; end
    lo = max(P.edges(k) - P.tj, 0); hi = max(P.edges(k+1) - P.tj, 0);
    S  = S  + wk * omori(lo, hi, c, p);
    Sc = Sc + wk * c*(exp(-p*log(hi+c)) - exp(-p*log(lo+c)));
    Sp = Sp + wk * (omori(lo,hi,c,p+h) - omori(lo,hi,c,p-h)) / (2*h);
end
comp = sum(prod .* fin .* S);
f = -(sum(P.wi .* log(lam)) - mu*bgT - comp);
if nargout > 1
    w = P.wi(P.I) .* phi ./ lam(P.I);
    pr = prod .* fin;
    g = zeros(1,7);
    g(1) = sum(P.wi .* mu .* P.u ./ lam) - mu*bgT;
    g(2) = sum(w) - comp;
    g(3) = ln10 * (sum(w .* P.dm(P.J)) - sum(pr .* S .* P.dm));
    g(4) = -p*c*sum(w ./ (P.dt + c)) - sum(pr .* Sc);
    g(5) = -sum(w .* ldt) - sum(pr .* Sp);
    g(6) = sum(w .* (-2 + 2*(1+gm)*P.r2./(d2 + P.r2))) - sum(prod .* dFd .* S);
    g(7) = sum(w .* (1 - gm*log1p(P.r2/d2))) - sum(prod .* dFg .* S);
    g = -g;
end
end

function I = omori(lo, hi, c, p)
% integral of (t+c)^-p from lo to hi; valid for p below, at, or above 1
a = log(lo + c); b = log(hi + c);
e = 1 - p;
if abs(e) < 1e-6
    I = b - a;
else
    I = exp(e*a) .* expm1(e*(b - a)) / e;
end
end

function [q, info] = robustFit(P, cfg, qStart, fixv)
% Fallback ladder, always ending in a finite fit. tier 1: all parameters free, converged.
% tier 2: best of several starts, not fully converged. tier 3: a parameter hit a
% bound, so c, p and gamma were held at typical values.
%      log mu     log K    alpha  log c      p    log d    log gamma
lb = [log(1e-3) log(1e-5)  0     log(1e-5)  0.5  log(0.05) log(0.1)];
ub = [log(50)   log(5)     2.3   log(2)     2.5  log(50)   log(4)];
def = [log(0.5) log(0.02)  0.8   log(0.005) 1.05 log(1)    log(0.6)];
free = true(1,7);
if ~isempty(fixv), free = isnan(fixv); end
if isempty(qStart), qStart = def; end
starts = [qStart; def; def + [0.5 -1.0 0.3 -2.0 0.15 0.7 0.4]];
best = inf; q = def; conv = false; gm = NaN;
warm = any(qStart ~= def);
for k = 1:size(starts,1)
    s = starts(k,:); if ~isempty(fixv), s(~free) = fixv(~free); end
    [qk, fk, ok, gk] = bfgs(P, s, lb, ub, free, cfg.maxIt);
    if fk < best, best = fk; q = qk; conv = ok; gm = gk; end
    atB = free & (q - lb < 0.005*(ub-lb) | ub - q < 0.005*(ub-lb));
    % a warm start may stop after one run; a cold start always tries at least two
    if conv && ~any(atB) && (warm || k > 1), break; end
end
tier = 1; if ~conv, tier = 2; end
atB = free & (q - lb < 0.005*(ub-lb) | ub - q < 0.005*(ub-lb));
if any(atB) && isempty(fixv)
    s = q; hold = [4 5 7]; s(hold) = def(hold); fr = true(1,7); fr(hold) = false;
    [q3, f3, ~, g3] = bfgs(P, s, lb, ub, fr, cfg.maxIt);
    if isfinite(f3), q = q3; best = f3; gm = g3; tier = 3; atB = fr & (q - lb < 0.005*(ub-lb) | ub - q < 0.005*(ub-lb)); end
end
info.tier = tier; info.nll = best; info.gmax = gm; info.nAtBound = sum(atB);
end

function [q, f, ok, gmax] = bfgs(P, q0, lb, ub, free, maxIt)
% Bounded quasi-Newton: each free parameter is mapped to an unbounded one.
w = ub - lb;
s = min(max((q0 - lb)./w, 0.01), 0.99);
z = log(s(free)./(1 - s(free)));
[f, g] = evalz(z, P, q0, lb, w, free);
n = numel(z); H = eye(n)/max(1, norm(g)); ok = false; slow = 0;
for it = 1:maxIt
    d = -(H*g')';
    if ~(d*g' < 0), H = eye(n)/max(1,norm(g)); d = -(H*g')'; end
    if max(abs(d)) > 1.5, d = d*1.5/max(abs(d)); end
    step = 1; accepted = false;
    while step > 1e-6
        zn = z + step*d;
        fn = evalz(zn, P, q0, lb, w, free);
        if isfinite(fn) && fn <= f + 1e-4*step*(d*g'), accepted = true; break; end
        step = step/4;
    end
    if ~accepted, ok = max(abs(g)) < 2; break; end
    [fn, gn] = evalz(zn, P, q0, lb, w, free);
    sk = (zn - z)'; yk = (gn - g)';
    if yk'*sk > 1e-10
        rho = 1/(yk'*sk); V = eye(n) - rho*sk*yk';
        if it == 1, H = eye(n)*(yk'*sk)/(yk'*yk); end
        H = V*H*V' + rho*(sk*sk');
    end
    if f - fn < 0.01, slow = slow + 1; else, slow = 0; end
    z = zn; f = fn; g = gn;
    if max(abs(g)) < 0.05 || slow >= 4, ok = true; break; end
end
q = q0; q(free) = lb(free) + w(free) ./ (1 + exp(-z)); gmax = max(abs(g));
end

function [f, g] = evalz(z, P, q0, lb, w, free)
q = q0;
s = 1 ./ (1 + exp(-z));
q(free) = lb(free) + w(free).*s;
if nargout > 1
    [f, gq] = nllGrad(q, P);
    g = gq(free) .* w(free) .* s .* (1 - s);
    g(~isfinite(g)) = 0;
else
    f = nllGrad(q, P);
end
if ~isfinite(f), f = 1e12; end
end

function [p1, p7] = score(q, P, B, cfg, Tb, nW)
% 1-day forecasts issued daily and 7-day forecasts issued weekly, for the interior
% scoring box, using only the quakes the (incomplete) catalog had recorded by then.
mu = exp(q(1)); K = exp(q(2)); a = q(3); c = exp(q(4)); p = q(5); d2 = exp(2*q(6)); gm = exp(q(7));
O = P.obs;
fin = mean(exp(-gm*log1p(P.fW.^2/d2)) - exp(-gm*log1p(P.fT.^2/d2)), 2);
w = K * exp(a*log(10)*(O.m - cfg.M0)) .* fin;
bg = mu * P.bgFracRg;
% Mean direct offspring per unit Omori integral (b = 1, five magnitude units)
beta = log(10); g = a*log(10); L = 5;
if abs(beta - g) < 1e-6, mg = beta*L; else, mg = beta*(exp((g-beta)*L)-1)/(g-beta); end
kbar = K * exp(g*(cfg.thr - cfg.M0)) * mg / (1 - exp(-beta*L));
[e1, R1] = cascade(1, kbar, c, p); [e7, R7] = cascade(7, kbar, c, p);
p1 = zeros(7*nW,1); p7 = zeros(nW,1);
for k = 1:7*nW
    t0 = Tb + k - 1; j = O.t <= t0; age = t0 - O.t(j);
    p1(k) = predict(age, w(j), bg, e1, R1, c, p);
    if mod(k,7) == 1, p7((k+6)/7) = predict(age, w(j), bg, e7, R7, c, p); end
end
end

function [e, R] = cascade(H, kbar, c, p)
% R(k): expected events in the window produced by one event in time bin k,
% counting itself and all later generations of its aftershocks.
e = [0, H*logspace(-4, 0, 30)];
nb = numel(e) - 1; R = zeros(nb,1); mid = (e(1:nb) + e(2:end))/2;
for k = nb:-1:1
    lo = max(e(k:nb) - mid(k), 0); hi = e(k+1:end) - mid(k);
    h = kbar * omori(lo, hi, c, p);
    self = min(h(1), 0.9);
    R(k) = (1 + sum(h(2:end)' .* R(k+1:nb))) / (1 - self);
end
end

function n = predict(age, w, bg, e, R, c, p)
% Expected count in the window: background plus known parents, then their cascades.
nb = numel(R); cum = zeros(nb+1,1);
for k = 2:nb+1
    cum(k) = sum(w .* omori(age, age + e(k), c, p));
end
n = sum((diff(cum) + bg*diff(e(:))) .* R);
end

function n = countIn(t, lo, hi)
n = zeros(numel(lo),1);
for k = 1:numel(lo), n(k) = sum(t > lo(k) & t <= hi(k)); end
end

function lightTheme(f)
% Newer MATLAB versions follow the desktop's dark mode; force readable light charts.
try
    if ~isempty(which('theme')), theme(f, 'light'); end
catch
end
end

function L = logLik(o, p)
% Poisson log-likelihood of each day's true count under the 1-day forecast
p = max(p, 1e-9); L = o.*log(p) - p - gammaln(o+1);
end

function d = pdev(o, p)
p = max(p, 1e-9); term = zeros(size(o)); k = o > 0;
term(k) = o(k).*log(o(k)./p(k));
d = 2*mean(term - (o - p));
end

function v = pct(x, q)
x = sort(x(~isnan(x))); n = numel(x);
h = min(max(n*q/100 + 0.5, 1), n); l = floor(h);
v = x(l) + (h-l)*(x(min(l+1,n)) - x(l));
end

function flush()
if exist('OCTAVE_VERSION','builtin'), fflush(stdout); else, drawnow; end
end
