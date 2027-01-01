function out = calibrate_red1(max_iter)
% -------------------------------------------------------------------------
% MBAM step 4 for reduction 1 (wc_PLL -> inf).
% Fits the 13 remaining log-parameters of inverter_model_red1.m to the
% full model's outputs at theta0 (weighted least squares, Levenberg-
% Marquardt). No Optimization Toolbox needed.
%
% Needs fim_results.mat, inverter_model_mpc.m, inverter_model_red1.m.
% Saves fim_results_red1.mat for the second MBAM iteration.
% -------------------------------------------------------------------------
if nargin < 1, max_iter = 30; end

B = load('fim_results.mat', 'J', 'names', 'theta0', 'p', 'cfg');
p = B.p;  cfg = B.cfg;
keep   = ~strcmp(B.names, 'wc_PLL');
names  = B.names(keep);
theta0 = B.theta0(:);  theta0 = theta0(keep);
phi    = log(theta0);
np = numel(phi);  ns = numel(cfg.scenarios);
h  = cfg.h;

pool = setup_pool({'inverter_model_mpc', 'inverter_model_red1'});
fprintf('Parallel pool: %d workers\n', pool.NumWorkers);

%% Target (full model) and starting point (reduced model)
fprintf('Simulating full and reduced models at nominal parameters ...\n');
target = eval_many(phi, p, names, cfg, false);    % wc_PLL stays nominal
f      = eval_many(phi, p, names, cfg, true);
r = f - target;
N = numel(r);
r_start = r;
fprintf('Before calibration: ||r|| = %.4g, RMS = %.4g sigma\n', norm(r), norm(r)/sqrt(N));

%% Levenberg-Marquardt
J = B.J(:, keep);          % full-model J: good first approximation
exact = false;             % true once J is the reduced model's own
mu = 1e-3;
for it = 1:max_iter
    tic;
    D = sqrt(sum(J.^2, 1))';
    accepted = false;
    while mu < 1e8
        step = [J; sqrt(mu)*diag(D)] \ [-r; zeros(np,1)];
        step = step * min(1, 0.5/max(abs(step)));    % trust limit
        try
            r_new = eval_many(phi + step, p, names, cfg, true) - target;
        catch err
            fprintf('   trial failed: %s\n', err.message);
            r_new = inf(N,1);
        end
        if norm(r_new) < norm(r), accepted = true; break; end
        if ~exact, break; end            % first get the true Jacobian
        mu = mu*10;
    end

    if accepted
        gain = 1 - (norm(r_new)/norm(r))^2;
        phi = phi + step;  r = r_new;  mu = max(mu/10, 1e-7);
        fprintf('iter %2d: ||r|| = %.4g  max step %.2e  (%.0f s)\n', ...
                it, norm(r), max(abs(step)), toc);
        if gain < 1e-6 || max(abs(step)) < 1e-5, break; end
    elseif exact
        fprintf('No further improvement.\n');
        break;
    end
    J = jacobian(phi, p, names, cfg, h);
    exact = true;
end

%% Jacobian and FIM of the calibrated reduced model
J = jacobian(phi, p, names, cfg, h);
[~, S, W] = svd(J, 'econ');
lambda = flipud(diag(S).^2);
V = fliplr(W);
[~, imax] = max(abs(V(:,1)));
V(:,1) = V(:,1)*sign(V(imax,1));
FIM = J'*J;

theta = exp(phi);
for j = 1:np, p.(names{j}) = theta(j); end

%% Report
fprintf('\nAfter calibration: ||r|| = %.4g, RMS = %.4g sigma\n', norm(r), norm(r)/sqrt(N));
fprintf('\n%-8s %14s %14s %10s\n', 'param', 'nominal', 'calibrated', 'change %');
for j = 1:np
    fprintf('%-8s %14.6g %14.6g %+10.3f\n', names{j}, theta0(j), theta(j), ...
            100*(theta(j)/theta0(j) - 1));
end
fprintf('\nNew lambda_1 = %.4e, lambda_%d = %.4e\n', lambda(1), np, lambda(end));

compare_plots(target, r, p, cfg);

theta0 = theta;            % iteration 2 starts from the calibrated values
removed = 'wc_PLL';
save('fim_results_red1.mat', 'J', 'FIM', 'V', 'lambda', 'names', 'theta0', ...
     'p', 'cfg', 'removed', '-v7.3');

out.names = names;  out.theta = theta;
out.rms_before = norm(r_start)/sqrt(N);
out.rms_after  = norm(r)/sqrt(N);
end

% =========================================================================
function pool = setup_pool(files)
pool = gcp('nocreate');
if isempty(pool)
    c = parcluster;
    pool = parpool(c, c.NumWorkers);
end
for i = 1:numel(files)
    src = which(files{i});
    if isempty(src), error('%s.m is not on the path.', files{i}); end
    wait(parfevalOnAll(pool, @addpath, 0, fileparts(src)));
    q = parfevalOnAll(pool, @exist, 1, files{i});  wait(q);
    if any(fetchOutputs(q) ~= 2), addAttachedFiles(pool, {src}); end
end
end

% -------------------------------------------------------------------------
function J = jacobian(phi, p, names, cfg, h)
n = numel(phi);
R = eval_many([bsxfun(@plus, phi, h*eye(n)), bsxfun(@plus, phi, -h*eye(n))], ...
              p, names, cfg, true);
J = (R(:,1:n) - R(:,n+1:end)) / (2*h);
end

% -------------------------------------------------------------------------
function R = eval_many(P, p, names, cfg, reduced)
% One output column per column of P (log-parameters), scaled by sigma.
ns = numel(cfg.scenarios);  nP = size(P,2);
C = cell(ns, nP);
opts = parforOptions(gcp, 'RangePartitionMethod', 'fixed', 'SubrangeSize', 1);
parfor (k = 1:ns*nP, opts)
    s = mod(k-1, ns) + 1;
    j = floor((k-1)/ns) + 1;
    C{k} = outputs(P(:,j), p, names, cfg, cfg.scenarios{s}, reduced);
end
R = cell(1, nP);
for j = 1:nP, R{j} = vertcat(C{:,j}); end
R = [R{:}];
end

% -------------------------------------------------------------------------
function f = outputs(phi, p, names, cfg, scenario, reduced)
for j = 1:numel(names)
    p.(names{j}) = exp(phi(j));
end
scn = build_scenario(scenario, p);
if reduced
    model = @inverter_model_red1;
else
    model = @inverter_model_mpc;
end
x0 = steady_state(model, p, scn.u_fun(0), reduced);
X  = simulate(model, p, scn, x0, cfg);
if reduced
    cols = [1 2 11 12];  v = X(:,13);  phi_PLL = X(:,3);
else
    cols = [1 2 12 13];  v = X(:,3);   phi_PLL = X(:,4);
end
f_PLL = (p.wn - p.kp_PLL*v + p.ki_PLL*phi_PLL) / (2*pi);
Y = bsxfun(@rdivide, [X(:,cols), f_PLL], cfg.sigma);
f = Y(:);
end

% -------------------------------------------------------------------------
function x = steady_state(model, p, u, reduced)
i_od = u(2)/(1.5*u(3));  i_oq = u(1)/(1.5*u(3));
x = [u(1); u(2); 0; (u(4) - p.wn)/p.ki_PLL; 0; i_oq/p.ki_pq; i_od/p.ki_pq; ...
     0; 0; i_od; i_oq; i_od; i_oq; 0; u(3)];
if reduced, x(3) = []; end             % no vod_f state
n = numel(x);
for it = 1:50
    r = model(0, x, u, p);
    A = zeros(n);
    for i = 1:n
        h = 1e-6*max(1, abs(x(i)));  e = zeros(n,1);  e(i) = h;
        A(:,i) = (model(0, x+e, u, p) - model(0, x-e, u, p)) / (2*h);
    end
    dx = -(A\r);
    x  = x + dx;
    if max(abs(dx)./max(1, abs(x))) < 1e-9, return; end
end
error('Steady state did not converge.');
end

% -------------------------------------------------------------------------
function X = simulate(model, p, scn, x0, cfg)
Ts = cfg.Ts;
edges = unique(round([0, scn.t_break(:)', scn.t_end]/Ts)*Ts);
opts  = odeset('RelTol', cfg.RelTol, 'AbsTol', cfg.AbsTol);
x = x0(:);  X = x';
for k = 1:numel(edges)-1
    n0 = round(edges(k)/Ts);  n1 = round(edges(k+1)/Ts);  t1 = n1*Ts;
    ts = (n0:n1)'*Ts;
    if numel(ts) == 2
        tsol = [ts(1); mean(ts); ts(2)];  keep = [1 3];
    else
        tsol = ts;  keep = 1:numel(ts);
    end
    g = @(tt, xx) model(tt, xx, scn.u_fun(min(tt, t1 - 1e-9)), p);
    [~, xx] = ode15s(g, tsol, x, opts);
    if size(xx,1) ~= numel(tsol)
        error('ode15s stopped early in scenario %s.', scn.name);
    end
    xx = xx(keep, :);
    X = [X; xx(2:end, :)]; %#ok<AGROW>
    x = xx(end, :)';
end
end

% -------------------------------------------------------------------------
function compare_plots(target, r, p, cfg)
labels = {'P [W]', 'Q [var]', 'i_{od} [A]', 'i_{oq} [A]', 'f_{PLL} [Hz]'};
fprintf('\nRMS error in physical units (P, Q, i_od, i_oq, f)\n');
i0 = 0;
for s = 1:numel(cfg.scenarios)
    scn = build_scenario(cfg.scenarios{s}, p);
    nt = round(scn.t_end/cfg.Ts) + 1;
    idx = i0 + (1:5*nt);  i0 = idx(end);
    Yf = bsxfun(@times, reshape(target(idx), nt, 5), cfg.sigma);
    E  = bsxfun(@times, reshape(r(idx), nt, 5), cfg.sigma);
    fprintf('%-12s %s\n', scn.name, sprintf('%11.3e', sqrt(mean(E.^2, 1))));
    t = (0:nt-1)'*cfg.Ts;
    figure('Name', scn.name);
    for q = 1:5
        subplot(5,2,2*q-1);
        plot(t, Yf(:,q), 'k', t, Yf(:,q) + E(:,q), 'r--'); grid on;
        ylabel(labels{q});
        if q == 1, title('full (black), reduced (red)'); end
        subplot(5,2,2*q);
        plot(t, E(:,q), 'b'); grid on;
        if q == 1, title('reduced - full'); end
    end
    xlabel('t [s]');
end
end

% -------------------------------------------------------------------------
function scn = build_scenario(name, p)
V0 = p.V_grid;  wn = p.wn;
H  = @(t, t0) double(t >= t0 - 1e-12);
P0 = 2000;  Q0 = 0;
scn.name = name;
switch name
    case 'power_step'
        scn.t_end = 10;  scn.t_break = 3;
        scn.u_fun = @(t) [1000 + 1000*H(t,3); 500*H(t,3); V0; wn; 0; 0; 0];
    case 'freq_event'
        ramp = @(t) -1*min(max(t - 2, 0), 1);
        scn.t_end = 8;  scn.t_break = [2 3];
        scn.u_fun = @(t) [P0; Q0; V0; wn + 2*pi*ramp(t); 0; 0; 0];
    case 'phase_jump'
        scn.t_end = 5;  scn.t_break = 2;
        scn.u_fun = @(t) [P0; Q0; V0; wn; (20*pi/180)*H(t,2); 0; 0];
    case 'prbs'
        Tb = 0.05;  scn.t_end = 10;  nb = ceil(scn.t_end/Tb);
        st = RandStream('mt19937ar', 'Seed', 1);
        bP = sign(randn(st,nb,1));  bQ = sign(randn(st,nb,1));
        bV = sign(randn(st,nb,1));
        edges = (0:nb)*Tb;  scn.t_break = edges(2:end-1);
        idx = @(t) min(floor(t/Tb + 1e-9) + 1, nb);
        scn.u_fun = @(t) [1000 + 300*bP(idx(t)); 200*bQ(idx(t)); ...
                          V0*(1 + 0.03*bV(idx(t))); wn; 0; 0; 0];
    otherwise
        error('Unknown scenario "%s".', name);
end
end