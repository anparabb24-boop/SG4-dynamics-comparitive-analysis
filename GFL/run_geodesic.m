function out = run_geodesic(direction, max_steps, fresh)
% -------------------------------------------------------------------------
% MBAM step 2: geodesic on the model manifold of the 15th-order inverter.
%
%   out = run_geodesic(+1, 3);        % short test run
%   out = run_geodesic(+1);           % continues from those 3 steps
%   out = run_geodesic(-1);           % reuses the same setup
%   out = run_geodesic(+1, 500, true) % discard the saved run and restart
%
% Run build_fim.m once first. Its fim_results.mat supplies J, the
% eigenvectors, theta0, the parameters and the simulation settings.
% max_steps is the TOTAL number of steps, including resumed ones.
%
% Requires inverter_model_mpc.m on the path and the Parallel Computing
% Toolbox. Work is split into one task per (perturbation, scenario).
% -------------------------------------------------------------------------
if nargin < 1, direction = +1; end
if nargin < 2, max_steps = 500; end
if nargin < 3, fresh = false; end

%% Results of build_fim.m
if exist('fim_results.mat', 'file') ~= 2
    error('fim_results.mat not found. Run build_fim.m once first.');
end
B = load('fim_results.mat', 'J', 'V', 'lambda', 'names', 'theta0', 'p', 'cfg');
names = B.names;  p = B.p;
phi0  = log(B.theta0(:));

% Model settings come from build_fim, so both use the same residuals
cfg.scenarios = B.cfg.scenarios;
cfg.Ts     = B.cfg.Ts;
cfg.sigma  = B.cfg.sigma;
cfg.h1     = B.cfg.h;
cfg.RelTol = B.cfg.RelTol;
cfg.AbsTol = B.cfg.AbsTol;

% Geodesic settings
cfg.h2         = 5e-3;                 % step for a_v
cfg.dphi_step  = 0.2;                  % largest change in any log-parameter per step
cfg.drift_tol  = 0.01;                 % allowed change of speed ratio per step
cfg.speed_max  = 0.10;                 % stop if |speed ratio - 1| exceeds this
cfg.lambda_min = 1e-4;                 % stop when lambda1/lambda1(0) falls below this
cfg.dphi_max   = 8;                    % stop when any |phi - phi0| exceeds this
cfg.min_scale  = 1/64;                 % smallest step-size multiplier

if p.use_limiter || any(strcmp(cfg.scenarios, 'voltage_sag'))
    warning('fim_results.mat includes the limiter or voltage_sag: the path may not be smooth.');
end
if cfg.RelTol > 1e-10
    warning('RelTol = %g may be too loose for second differences.', cfg.RelTol);
end

pool = gcp('nocreate');
if isempty(pool)
    c = parcluster;                    % default profile, all its workers
    pool = parpool(c, c.NumWorkers);
end
fprintf('Parallel pool: %d workers\n', pool.NumWorkers);

% Make sure every worker can find the model file
src = which('inverter_model_mpc');
if isempty(src)
    error('inverter_model_mpc.m is not on the path. cd to its folder or use addpath.');
end
wait(parfevalOnAll(pool, @addpath, 0, fileparts(src)));
if ~workers_see_model(pool)
    addAttachedFiles(pool, {src});     % workers cannot read that folder
    if ~workers_see_model(pool)
        error('Workers still cannot find inverter_model_mpc.m. Run delete(gcp) and retry.');
    end
end
E = @(P) eval_many(P, p, names, cfg);  % one residual column per column of P
tag = 'plus';  if direction < 0, tag = 'minus'; end
file = ['geodesic_' tag '.mat'];
key = struct('J', norm(B.J, 'fro'), 'phi0', phi0, 'p', p, 'cfg', ...
             struct('scenarios', {cfg.scenarios}, 'Ts', cfg.Ts, 'sigma', cfg.sigma, ...
                    'h1', cfg.h1, 'h2', cfg.h2, 'RelTol', cfg.RelTol, 'AbsTol', cfg.AbsTol));

lam0 = B.lambda(:);                    % ascending
s0 = 1;                                % ||J0*v(0)|| = 1 by construction

%% Resume, or set up the initial point
resume = false;
if ~fresh && exist(file, 'file') == 2
    C = load(file);
    resume = isfield(C, 'key') && isequal(C.key, key);
end

if resume
    H = C.H;  a = C.a;  scale = C.scale;  f0 = C.f0;  reason = C.reason;
    phi = H.phi(:,end);  v = H.v(:,end);  tau = H.tau(end);
    fprintf('Resuming %s at step %d\n', file, numel(H.tau)-1);
    if strncmp(reason, 'step size too small', 19)
        scale = 1;  reason = '';       % retry after a failed run
    end
    if ~isempty(reason) && ~strcmp(reason, 'maximum number of steps')
        fprintf('This run already stopped: %s. Use fresh = true to restart.\n', reason);
        out = H;  out.names = names;  out.reason = reason;
        plot_history(H, names, phi0, tag);
        return;
    end
else
    % v(0) = +/-v1/sqrt(lambda1). a is quadratic in v, so it is the same
    % for both directions and is computed only once.
    vp = B.V(:,1) / sqrt(lam0(1));
    S0 = [];
    if exist('geodesic_setup.mat', 'file') == 2
        S0 = load('geodesic_setup.mat');
        if ~isequal(S0.key, key), S0 = []; end
    end
    if isempty(S0)
        fprintf('Initial setup (7 model evaluations) ...\n');
        tic;
        [U, S, W] = svd(B.J, 'econ');
        vn = norm(vp);  u = vp/vn;
        hs = cfg.h2 * [1 0.5 2];
        % all 7 evaluations in one parallel batch
        R = E([phi0, bsxfun(@plus, phi0, u*hs), bsxfun(@minus, phi0, u*hs)]);
        f0 = R(:,1);
        if numel(f0) ~= size(B.J,1)
            error('J in fim_results.mat does not match this simulation. Rerun build_fim.m.');
        end
        A = zeros(numel(phi0), 3);
        for k = 1:3
            fp = R(:,1+k);  fm = R(:,4+k);
            av = vn^2 * (fp - 2*f0 + fm) / hs(k)^2;
            A(:,k) = -W * ((U'*av) ./ diag(S));
            if k == 1
                Ju = B.J*u;
                err = norm((fp - fm)/(2*hs(k)) - Ju) / norm(Ju);
                fprintf('consistency with build_fim J: relative difference %.2e\n', err);
                if err > 0.05
                    warning('Saved J disagrees with the simulation. Check build_fim settings.');
                end
            end
        end
        clear R
        a0 = A(:,1);
        fprintf('h2 check: relative change in a = %.2e (h2/2), %.2e (2*h2)\n', ...
                norm(A(:,2) - a0)/norm(a0), norm(A(:,3) - a0)/norm(a0));
        fprintf('Setup took %.1f s\n', toc);
        save('geodesic_setup.mat', 'key', 'f0', 'a0');
    else
        fprintf('Reusing geodesic_setup.mat\n');
        f0 = S0.f0;  a0 = S0.a0;
    end

    phi = phi0;  v = direction*vp;  a = a0;  tau = 0;  scale = 1;
    H.tau = 0;  H.phi = phi;  H.v = v;  H.lambda = lam0;
    H.speed = norm(B.J*v)/s0;  H.disp = 0;
end
fprintf('lambda_1 = %.4e, lambda_14 = %.4e\n', lam0(1), lam0(end));

%% RK4 integration
reason = 'maximum number of steps';
step = numel(H.tau) - 1;
while step < max_steps
    dt = scale * cfg.dphi_step / max(abs(v));
    tic;
    ok = true;  msg = '';
    try
        v2 = v + dt/2*a;
        a2 = rhs(E, phi + dt/2*v,  v2, cfg, cfg.h2);
        v3 = v + dt/2*a2;
        a3 = rhs(E, phi + dt/2*v2, v3, cfg, cfg.h2);
        v4 = v + dt*a3;
        a4 = rhs(E, phi + dt*v3,   v4, cfg, cfg.h2);
        phi_new = phi + dt/6*(v + 2*v2 + 2*v3 + v4);
        v_new   = v   + dt/6*(a + 2*a2 + 2*a3 + a4);
        [a_new, d_new] = rhs(E, phi_new, v_new, cfg, cfg.h2);
        speed = norm(d_new.Jv)/s0;
        if ~isfinite(speed) || abs(speed - H.speed(end)) > cfg.drift_tol
            ok = false;  msg = sprintf('speed drift (ratio %.4f)', speed);
        end
    catch err
        ok = false;  msg = err.message;
    end

    if ~ok
        scale = scale/2;
        fprintf('   rejected: %s\n', msg);
        if scale < cfg.min_scale
            reason = ['step size too small: ' msg];
            break;
        end
        continue;
    end

    % accept
    step = step + 1;
    if abs(speed - H.speed(end)) < cfg.drift_tol/8
        scale = min(1, 1.5*scale);
    end
    phi = phi_new;  v = v_new;  a = a_new;  tau = tau + dt;
    H.tau(end+1)      = tau;
    H.phi(:,end+1)    = phi;
    H.v(:,end+1)      = v;
    H.lambda(:,end+1) = d_new.lambda;
    H.speed(end+1)    = speed;
    H.disp(end+1)     = norm(d_new.f - f0);
    reason_now = '';
    save_state(file, H, a, scale, f0, key, reason_now, names, phi0, direction);

    [dmax, j] = max(abs(phi - phi0));
    ratio = d_new.lambda(1)/lam0(1);
    fprintf(['step %3d  tau %.4g  l1/l1(0) %.2e  l2/l1 %.2e  speed %.4f  ' ...
             'disp %.3g  max dphi %+.3f (%s)  %.1f s\n'], ...
            step, tau, ratio, d_new.lambda(2)/d_new.lambda(1), speed, ...
            H.disp(end), phi(j) - phi0(j), names{j}, toc);

    if ratio < cfg.lambda_min,            reason = 'boundary: lambda_1 collapsed'; break; end
    if dmax > cfg.dphi_max,               reason = 'parameter excursion cap';      break; end
    if abs(speed - 1) > cfg.speed_max,    reason = 'speed not conserved';          break; end
end

fprintf('\nStopped: %s\n', reason);
save_state(file, H, a, scale, f0, key, reason, names, phi0, direction);
out = H;  out.names = names;  out.reason = reason;
plot_history(H, names, phi0, tag);
end

% =========================================================================
function [a, d] = rhs(E, phi, v, cfg, h2)
% Geodesic acceleration (31 model evaluations) and diagnostics.
n = numel(phi);
vn = norm(v);  u = v/vn;
P = [bsxfun(@plus, phi,  cfg.h1*eye(n)), ...
     bsxfun(@plus, phi, -cfg.h1*eye(n)), ...
     phi + h2*u, phi - h2*u, phi];
R = E(P);
J  = (R(:,1:n) - R(:,n+1:2*n)) / (2*cfg.h1);
f  = R(:,end);
av = vn^2 * (R(:,2*n+1) - 2*f + R(:,2*n+2)) / h2^2;
[U, S, W] = svd(J, 'econ');
a = -W * ((U'*av) ./ diag(S));
d.lambda = flipud(diag(S).^2);
d.Jv = J*v;
d.f  = f;
end

% -------------------------------------------------------------------------
function save_state(file, H, a, scale, f0, key, reason, names, phi0, direction)
save(file, 'H', 'a', 'scale', 'f0', 'key', 'reason', 'names', 'phi0', 'direction');
end

% -------------------------------------------------------------------------
function ok = workers_see_model(pool)
q = parfevalOnAll(pool, @exist, 1, 'inverter_model_mpc');
wait(q);
ok = all(fetchOutputs(q) == 2);
end

% -------------------------------------------------------------------------
function R = eval_many(P, p, names, cfg)
% Residuals for every column of P. Each (scenario, column) pair is its own
% task and is handed out one at a time, so a slow scenario (prbs) does not
% leave other workers idle.
ns = numel(cfg.scenarios);  nP = size(P,2);
C = cell(ns, nP);
opts = parforOptions(gcp, 'RangePartitionMethod', 'fixed', 'SubrangeSize', 1);
parfor (k = 1:ns*nP, opts)
    s = mod(k-1, ns) + 1;
    j = floor((k-1)/ns) + 1;
    C{k} = residual(P(:,j), p, names, cfg, cfg.scenarios{s});
end
R = cell(1, nP);
for j = 1:nP
    R{j} = vertcat(C{:,j});            % scenarios in cfg order
end
R = [R{:}];
end

% -------------------------------------------------------------------------
function f = residual(phi, p, names, cfg, scenario)
% One scenario, all QoIs, divided by sigma, stacked into one column.
for j = 1:numel(names)
    p.(names{j}) = exp(phi(j));
end
scn = build_scenario(scenario, p);
x0  = steady_state(p, scn.u_fun(0));
X   = simulate(p, scn, x0, cfg);
f_PLL = (p.wn - p.kp_PLL*X(:,3) + p.ki_PLL*X(:,4)) / (2*pi);
Y = bsxfun(@rdivide, [X(:,[1 2 12 13]), f_PLL], cfg.sigma);
f = Y(:);
end

% -------------------------------------------------------------------------
function x = steady_state(p, u)
x = zeros(15,1);
x(1) = u(1);  x(2) = u(2);  x(15) = u(3);
x(12) = u(2)/(1.5*u(3));  x(13) = u(1)/(1.5*u(3));
x(10) = x(12);  x(11) = x(13);
x(4)  = (u(4) - p.wn)/p.ki_PLL;
x(6)  = x(13)/p.ki_pq;  x(7) = x(12)/p.ki_pq;
for it = 1:50
    r = inverter_model_mpc(0, x, u, p);
    A = zeros(15);
    for i = 1:15
        h = 1e-6*max(1, abs(x(i)));  e = zeros(15,1);  e(i) = h;
        A(:,i) = (inverter_model_mpc(0, x+e, u, p) - ...
                  inverter_model_mpc(0, x-e, u, p)) / (2*h);
    end
    dx = -(A\r);
    x  = x + dx;
    if max(abs(dx)./max(1, abs(x))) < 1e-9, return; end
end
error('Steady state did not converge.');
end

% -------------------------------------------------------------------------
function X = simulate(p, scn, x0, cfg)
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
    g = @(tt, xx) inverter_model_mpc(tt, xx, scn.u_fun(min(tt, t1 - 1e-9)), p);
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
        st = RandStream('mt19937ar', 'Seed', 1);   % same bits as rng(1)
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

% -------------------------------------------------------------------------
function plot_history(H, names, phi0, tag)
dphi = bsxfun(@minus, H.phi, phi0);
vhat = bsxfun(@rdivide, H.v, sqrt(sum(H.v.^2, 1)));
figure('Name', ['Geodesic ' tag]);
styles = {'-','--'};
data = {dphi, vhat};
labels = {'\phi - \phi_0', 'normalised velocity'};
for k = 1:2
    subplot(2,2,k); hold on; grid on;
    c = lines(7);
    for j = 1:numel(names)
        plot(H.tau, data{k}(j,:), styles{ceil(j/7)}, ...
             'Color', c(mod(j-1,7)+1,:), 'LineWidth', 1.2);
    end
    xlabel('\tau'); title(labels{k});
end
legend(names, 'Interpreter', 'none', 'Location', 'best');
subplot(2,2,3);
semilogy(H.tau, H.lambda'); grid on; xlabel('\tau'); title('FIM eigenvalues');
subplot(2,2,4);
yyaxis left;  plot(H.tau, H.speed); ylabel('speed ratio');
yyaxis right; plot(H.tau, H.disp);  ylabel('data-space displacement');
grid on; xlabel('\tau');
end