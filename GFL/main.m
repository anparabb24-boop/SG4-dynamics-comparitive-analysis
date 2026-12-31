% -------------------------------------------------------------------------
% Event / transient simulation of the 15th-order grid-tied inverter
% (Rasheduzzaman, Mueller, Kimball - reduced-order microgrid model).
%
% Workflow
%   1. choose a scenario in cfg.scenario  (sag, frequency event, phase jump,
%      power step, PRBS identification experiment)
%   2. the script finds the pre-event steady state, simulates the event on a
%      uniform time grid, plots it and saves the data
%   3. optional: linearise (A,B,C,D), compare with the nonlinear response,
%      identify a model from the data (n4sid), run a demo MPC
%
% Requires inverter_model.m on the path. MATLAB R2016b+ (local functions in
% scripts). Optimization Toolbox (fsolve, quadprog) and System
% Identification Toolbox (n4sid) are optional; fallbacks are included.
% -------------------------------------------------------------------------
clear; clc; close all;

%% 1. Parameters (Tables I and II)
p.kp_pq = 0.01;   p.ki_pq = 0.10;
p.kp_c  = 1.00;   p.ki_c  = 100;
p.kp_PLL = 0.25;  p.ki_PLL = 2.00;

p.Lf = 4.20e-3;   p.rf = 0.5;
p.Lc = 0.60e-3;   p.rc = 0.425;
p.Cf = 15e-6;     p.Rd = 2.025;
p.wc = 50.26;     p.wn = 377;
p.wc_PLL = 7853.98;
p.V_grid = 83.3;                 % nominal grid voltage (L-N peak)

% Extensions
p.Lg = 0;  p.rg = 0;             % extra grid impedance: set e.g. p.Lg = 5e-3 for a weak grid
p.use_limiter = true;            % current magnitude limiter (matters in deep sags)
p.I_max       = 25;              % [A peak]
p.power_ctrl  = 'pi';            % 'pi' = original controller, 'ext' = external current refs (MPC)

%% 2. Configuration
cfg.scenario     = 'baseline';  % 'power_step' | 'voltage_sag' | 'freq_event' | 'phase_jump' | 'prbs' | 'baseline'
cfg.Ts           = 1e-3;           % output / sampling period [s]
cfg.noise_rel    = 0;              % measurement noise std as fraction of signal std (for ID data)
cfg.do_linearize = true;           % A,B,C,D + validation against the nonlinear response
cfg.do_id        = false;          % n4sid identification (needs System Identification Toolbox)
cfg.do_mpc       = false;          % demo MPC on the linearised model
cfg.save_data    = true;

%% 3. Scenario, initial condition, simulation
scn = build_scenario(cfg.scenario, p);
x0  = steady_state(p, scn.u_fun(0));          % start from true steady state
[t, X, U] = simulate(p, scn, x0, cfg.Ts);

% Algebraic signals for plotting
nT = numel(t);
w_PLL = zeros(nT,1); sat = false(nT,1);
for i = 1:nT
    [~, a] = inverter_model(t(i), X(i,:)', U(i,:)', p);
    w_PLL(i) = a.w_PLL;  sat(i) = a.sat;
end

% Measured outputs (all are states): P, Q, i_od, i_oq, v_od, v_oq
y_idx = [1 2 12 13 14 15];
Y = X(:, y_idx);
rng(0);
Y_meas = Y + cfg.noise_rel * randn(size(Y)) .* repmat(std(Y), nT, 1);

%% 4. Plots
figure('Name', ['Scenario: ' cfg.scenario], 'NumberTitle', 'off', 'Position', [100 80 1100 750]);

subplot(3,2,1);
plot(t, X(:,1), 'b-', t, X(:,2), 'r-', 'LineWidth', 1.4); hold on;
plot(t, U(:,1), 'b:', t, U(:,2), 'r:');
title('Power (solid) and commands (dotted)'); xlabel('t (s)'); ylabel('W, Var');
legend('P','Q','P^*','Q^*','Location','best'); grid on;

subplot(3,2,2);
plot(t, U(:,3), 'k--', t, hypot(X(:,14), X(:,15)), 'm-', 'LineWidth', 1.4);
title('Grid voltage and filter-capacitor voltage magnitude'); xlabel('t (s)'); ylabel('V');
legend('V_{grid}','|v_o|','Location','best'); grid on;

subplot(3,2,3);
plot(t, U(:,4)/(2*pi), 'k--', t, w_PLL/(2*pi), 'g-', 'LineWidth', 1.4);
title('Grid frequency and PLL frequency'); xlabel('t (s)'); ylabel('Hz');
legend('f_{grid}','f_{PLL}','Location','best'); grid on;

subplot(3,2,4);
plot(t, X(:,10), 'b-', t, X(:,11), 'r-', t, hypot(X(:,10), X(:,11)), 'k-', 'LineWidth', 1.2); hold on;
if p.use_limiter, plot(t([1 end]), p.I_max*[1 1], 'k:'); end
title('Inverter-side current (dq) and magnitude'); xlabel('t (s)'); ylabel('A');
legend('i_{ld}','i_{lq}','|i_l|','I_{max}','Location','best'); grid on;

subplot(3,2,5);
plot(t, X(:,12), 'b-', t, X(:,13), 'r-', 'LineWidth', 1.4);
title('Grid-side output current (dq)'); xlabel('t (s)'); ylabel('A');
legend('i_{od}','i_{oq}','Location','best'); grid on;

subplot(3,2,6);
plot(t, X(:,5)*180/pi, 'b-', 'LineWidth', 1.4); hold on;
plot(t, X(:,14), 'r-');
title('PLL angle \delta (deg) and v_{od} (V)'); xlabel('t (s)');
legend('\delta','v_{od}','Location','best'); grid on;

if exist('sgtitle', 'file') == 2, sgtitle(['Scenario: ' strrep(cfg.scenario,'_','\_')]); end

%% 5. Save data for identification / MPC work
if cfg.save_data
    Ts = cfg.Ts; %#ok<NASGU>
    save(['inverter_' cfg.scenario '.mat'], 't', 'X', 'U', 'Y', 'Y_meas', 'Ts', 'p', 'y_idx');

    % CSV for Python (pandas): one row per sample, named columns
    state_names = {'P','Q','vod_f','phi_PLL','delta','phi_P','phi_Q','gamma_d','gamma_q', ...
                   'i_ld','i_lq','i_od','i_oq','v_od','v_oq'};
    input_names = {'P_star','Q_star','V_grid','w_grid','phi_grid','i_ld_ext','i_lq_ext'};
    meas_names  = strcat('y_', {'P','Q','i_od','i_oq','v_od','v_oq'});   % noisy measurements
    T = array2table([t, X, U, Y_meas, w_PLL, double(sat)], 'VariableNames', ...
        [{'t'}, state_names, input_names, meas_names, {'w_PLL','limiter_active'}]);
    writetable(T, ['inverter_' cfg.scenario '.csv']);

    % Metadata (sample time, parameters) as JSON
    fid = fopen(['inverter_' cfg.scenario '_meta.json'], 'w');
    fwrite(fid, jsonencode(struct('scenario', cfg.scenario, 'Ts', cfg.Ts, 'params', p)));
    fclose(fid);
end

%% 6. Linearisation about the pre-event operating point
if cfg.do_linearize
    x_op = x0;  u_op = scn.u_fun(0);
    [A, B] = num_jac(x_op, u_op, p);
    C = eye(15);  C = C(y_idx, :);
    D = zeros(size(C,1), size(B,2));

    % Eigenvalues (small-signal stability / modes)
    ev = eig(A);
    [~, order] = sort(abs(ev));  ev = ev(order);
    fprintf('\nEigenvalues of the linearised model (slowest first)\n');
    fprintf('   real [1/s]     freq [Hz]   damping\n');
    for k = 1:numel(ev)
        fprintf('%12.2f %12.2f %10.3f\n', real(ev(k)), abs(imag(ev(k)))/(2*pi), -real(ev(k))/abs(ev(k)));
    end

    % Exact ZOH discretisation (augmented matrix exponential, no toolbox)
    n = size(A,1);  m = size(B,2);
    M  = expm([A B; zeros(m, n+m)] * cfg.Ts);
    Ad = M(1:n, 1:n);  Bd = M(1:n, n+1:end);

    % Replay the scenario input through the linear model
    dx = zeros(n,1);  Y_lin = zeros(nT, numel(y_idx));
    for k = 1:nT
        Y_lin(k,:) = (X(1,y_idx)' + C*dx)';
        dx = Ad*dx + Bd*(U(k,:)' - u_op(:));
    end

    figure('Name', 'Linear vs nonlinear', 'NumberTitle', 'off', 'Position', [150 100 1000 600]);
    names = {'P','Q','i_{od}','i_{oq}','v_{od}','v_{oq}'};
    for k = 1:6
        subplot(3,2,k);
        plot(t, Y(:,k), 'b-', t, Y_lin(:,k), 'r--', 'LineWidth', 1.2);
        title(names{k}); grid on; xlabel('t (s)');
        if k == 1, legend('nonlinear','linearised','Location','best'); end
    end
    if exist('sgtitle', 'file') == 2, sgtitle('Linearised model vs nonlinear simulation'); end

    if cfg.save_data
        save(['inverter_' cfg.scenario '_linmodel.mat'], 'A', 'B', 'C', 'D', 'Ad', 'Bd', 'x_op', 'u_op');
    end
end

%% 7. System identification (black-box, from the simulated data)
if cfg.do_id
    if exist('n4sid', 'file') == 2
        ds = 5;                                            % decimate to 5 ms
        z  = iddata(Y_meas(1:ds:end,:), U(1:ds:end,1:3), ds*cfg.Ts);   % inputs: P*, Q*, V_grid
        z  = detrend(z, 0);
        Ne = round(0.7*size(z,1));
        ze = z(1:Ne);  zv = z(Ne+1:end);
        fprintf('\nn4sid order sweep (validation fit, %% per output)\n');
        for nord = 2:12
            msys = n4sid(ze, nord);
            [~, fit] = compare(zv, msys);
            fprintf('order %2d : %s\n', nord, mat2str(round(fit(:)'), 3));
        end
    else
        warning('System Identification Toolbox not found: use the saved .mat data in your own ID code.');
    end
end

%% 8. Demo MPC (see local function mpc_demo)
if cfg.do_mpc
    mpc_demo(p);
end

% =========================================================================
%                              LOCAL FUNCTIONS
% =========================================================================

function scn = build_scenario(name, p)
% Returns scn.u_fun(t) -> 7x1 input vector (right-continuous in t),
% scn.t_break : times where u is discontinuous or has a kink,
% scn.t_end   : simulation length.
V0 = p.V_grid;  wn = p.wn;
H  = @(t, t0) double(t >= t0 - 1e-12);           % unit step
P0 = 2000;  Q0 = 0;
scn.name = name;
switch name
    case 'baseline'            % no event: constant commands, nominal grid
    scn.t_end = 10;  scn.t_break = [];
    scn.u_fun = @(t) [P0; Q0; V0; wn; 0; 0; 0];

    case 'power_step'          % original test: P 1000->2000 W, Q 0->500 Var at 3 s
        scn.t_end = 10;  scn.t_break = 3;
        scn.u_fun = @(t) [1000 + 1000*H(t,3); 500*H(t,3); V0; wn; 0; 0; 0];

    case 'voltage_sag'         % balanced sag: depth 50 %, 200 ms
        t_on = 2;  t_off = 2.2;  depth = 0.8;
        scn.t_end = 5;  scn.t_break = [t_on t_off];
        scn.u_fun = @(t) [P0; Q0; V0*(1 - depth*(H(t,t_on) - H(t,t_off))); wn; 0; 0; 0];

    case 'freq_event'          % grid frequency ramps down 1 Hz over 1 s and stays
        t_on = 2;  t_r = 1;  df = -1;
        ramp = @(t) df*min(max((t - t_on)/t_r, 0), 1);
        scn.t_end = 8;  scn.t_break = [t_on t_on + t_r];
        scn.u_fun = @(t) [P0; Q0; V0; wn + 2*pi*ramp(t); 0; 0; 0];

    case 'phase_jump'          % 20 degree grid phase-angle jump at 2 s
        scn.t_end = 5;  scn.t_break = 2;
        scn.u_fun = @(t) [P0; Q0; V0; wn; (20*pi/180)*H(t,2); 0; 0];

    case 'prbs'                % random binary excitation of P*, Q*, V_grid for identification
        Tb = 0.05;  scn.t_end = 10;  nb = ceil(scn.t_end/Tb);
        rng(1);
        bP = sign(randn(nb,1));  bQ = sign(randn(nb,1));  bV = sign(randn(nb,1));
        edges = (0:nb)*Tb;  scn.t_break = edges(2:end-1);
        idx = @(t) min(floor(t/Tb + 1e-9) + 1, nb);
        scn.u_fun = @(t) [1000 + 300*bP(idx(t)); 200*bQ(idx(t)); V0*(1 + 0.03*bV(idx(t))); wn; 0; 0; 0];

    otherwise
        error('Unknown scenario "%s".', name);
end
end

% -------------------------------------------------------------------------
function x0 = steady_state(p, u0)
% Equilibrium of the model for the constant input u0.
xg = zeros(15,1);
xg(1) = u0(1);  xg(2) = u0(2);  xg(15) = u0(3);
xg(12) = u0(2)/(1.5*u0(3));  xg(13) = u0(1)/(1.5*u0(3));
xg(10) = xg(12);  xg(11) = xg(13);
xg(4)  = (u0(4) - p.wn)/p.ki_PLL;
xg(6)  = xg(13)/p.ki_pq;  xg(7) = xg(12)/p.ki_pq;
f = @(x) inverter_model(0, x, u0, p);
x0 = [];
if exist('fsolve', 'file') == 2
    try
        x0 = fsolve(f, xg, optimset('Display', 'off', 'TolFun', 1e-10, 'TolX', 1e-10));
        if max(abs(f(x0))) > 1e-3, x0 = []; end
    catch
        x0 = [];
    end
end
if isempty(x0)                       % fallback: let the transient die out
    [~, xx] = ode15s(@(t,x) inverter_model(t, x, u0, p), [0 5 10], xg, odeset('RelTol',1e-8,'AbsTol',1e-8));
    x0 = xx(end,:)';
end
end

% -------------------------------------------------------------------------
function [t, X, U] = simulate(p, scn, x0, Ts)
% Integrates segment-by-segment so the stiff solver restarts at every
% discontinuity; results are returned on the uniform grid 0:Ts:t_end.
edges = unique(round([0, scn.t_break(:)', scn.t_end]/Ts)*Ts);
edges = edges(edges <= scn.t_end + 1e-12);
opts  = odeset('RelTol', 1e-6, 'AbsTol', 1e-6);
x = x0(:);  t = 0;  X = x';
for k = 1:numel(edges)-1
    n0 = round(edges(k)/Ts);  n1 = round(edges(k+1)/Ts);  t1 = n1*Ts;
    ts = (n0:n1)'*Ts;
    if numel(ts) == 2                % ode15s would return every step for a 2-point tspan
        tsol = [ts(1); mean(ts); ts(2)];  keep = [1 3];
    else
        tsol = ts;  keep = 1:numel(ts);
    end
    f = @(tt, xx) inverter_model(tt, xx, scn.u_fun(min(tt, t1 - 1e-9)), p);
    [~, xx] = ode15s(f, tsol, x, opts);
    xx = xx(keep, :);
    t = [t; ts(2:end)];                 %#ok<AGROW>
    X = [X; xx(2:end, :)];              %#ok<AGROW>
    x = xx(end, :)';
end
U = zeros(numel(t), 7);
for i = 1:numel(t), U(i,:) = scn.u_fun(t(i))'; end
end

% -------------------------------------------------------------------------
function [A, B] = num_jac(x, u, p)
% Central-difference Jacobians of inverter_model w.r.t. x and u.
f = @(xx, uu) inverter_model(0, xx, uu, p);
n = numel(x);  m = numel(u);
A = zeros(n, n);  B = zeros(n, m);
for i = 1:n
    h = 1e-6*max(1, abs(x(i)));  e = zeros(n,1);  e(i) = h;
    A(:,i) = (f(x + e, u) - f(x - e, u))/(2*h);
end
for j = 1:m
    h = 1e-6*max(1, abs(u(j)));  e = zeros(m,1);  e(j) = h;
    B(:,j) = (f(x, u + e) - f(x, u - e))/(2*h);
end
end

% -------------------------------------------------------------------------
function mpc_demo(p)
% Demo: MPC replaces the PI power controller. Its decision variables are the
% current references [i_ld*, i_lq*]; the plant is the full nonlinear model.
% Prediction model = linearisation (ext. current refs -> P,Q) discretised
% with ZOH at Tm. Constant output-disturbance estimator gives offset-free
% tracking. Template: add your own constraints / costs / scenarios.
V0 = p.V_grid;
Tm = 5e-3;  N = 40;  T_end = 3;

% Operating point from the PI-controlled steady state
u_pi = [1000; 0; V0; p.wn; 0; 0; 0];
x_op = steady_state(p, u_pi);
pm = p;  pm.power_ctrl = 'ext';  pm.use_limiter = false;
u_op = u_pi;  u_op(6) = x_op(10);  u_op(7) = x_op(11);   % i_l* = i_l at steady state

[A, B] = num_jac(x_op, u_op, pm);
idx = [1 2 3 4 5 8 9 10 11 12 13 14 15];      % drop phi_P, phi_Q (unused in ext mode)
Ar = A(idx, idx);  Br = B(idx, [6 7]);
nx = numel(idx);  nu = 2;  ny = 2;
C  = [eye(2), zeros(2, nx-2)];                % outputs: P, Q

M  = expm([Ar Br; zeros(nu, nx+nu)]*Tm);
Ad = M(1:nx, 1:nx);  Bd = M(1:nx, nx+1:end);

% Prediction matrices  y = Phi*dx0 + Gam*dU + d
Phi = zeros(ny*N, nx);  Gam = zeros(ny*N, nu*N);  Ap = eye(nx);
for i = 1:N
    Ap = Ad*Ap;
    Phi((i-1)*ny+(1:ny), :) = C*Ap;
    for j = 1:i
        Gam((i-1)*ny+(1:ny), (j-1)*nu+(1:nu)) = C*(Ad^(i-j))*Bd;
    end
end
Qb = kron(eye(N), diag([1/1e3^2, 1/5e2^2]));       % tracking weights
Rb = kron(eye(N), 1e-3*eye(nu));                   % move-size weights
D  = kron(eye(N) - diag(ones(N-1,1), -1), eye(nu));
E  = [eye(nu); zeros(nu*(N-1), nu)];
H  = Gam'*Qb*Gam + D'*Rb*D;  H = (H + H')/2;

Im = p.I_max/sqrt(2);                              % box limit on each current reference
lb = repmat([-Im - u_op(6); -Im - u_op(7)], N, 1);
ub = repmat([ Im - u_op(6);  Im - u_op(7)], N, 1);
have_qp = exist('quadprog', 'file') == 2;
if have_qp, qpo = optimoptions('quadprog', 'Display', 'off'); end

P_ref = @(t) 1000 + 1000*(t >= 1);   Q_ref = @(t) 500*(t >= 1);
nS = round(T_end/Tm);
x = x_op;  uprev = zeros(nu,1);  d = zeros(ny,1);  dx_prev = zeros(nx,1);
tl = zeros(nS,1);  yl = zeros(nS,2);  rl = zeros(nS,2);  ul = zeros(nS,2);
odeo = odeset('RelTol', 1e-6, 'AbsTol', 1e-6);

for k = 0:nS-1
    t   = k*Tm;
    dx0 = x(idx) - x_op(idx);
    y   = C*dx0;
    if k > 0                                        % disturbance estimate update
        d = d + (y - (C*(Ad*dx_prev + Bd*uprev) + d));
    end
    r  = [P_ref(t) - x_op(1); Q_ref(t) - x_op(2)];
    fv = Gam'*Qb*(Phi*dx0 + repmat(d, N, 1) - repmat(r, N, 1)) - D'*Rb*E*uprev;
    if have_qp
        Uo = quadprog(2*H, 2*fv, [], [], [], [], lb, ub, [], qpo);
    else
        Uo = min(max(-(H\fv), lb), ub);             % unconstrained solution, clipped
    end
    if isempty(Uo), Uo = zeros(nu*N, 1); end
    du = Uo(1:nu);
    ua = u_op;  ua(6:7) = u_op(6:7) + du;

    tl(k+1) = t;  yl(k+1,:) = [x(1) x(2)];  rl(k+1,:) = [P_ref(t) Q_ref(t)];  ul(k+1,:) = ua(6:7)';
    dx_prev = dx0;  uprev = du;

    [~, xx] = ode15s(@(tt, xx) inverter_model(tt, xx, ua, pm), [t, t + Tm/2, t + Tm], x, odeo);
    x = xx(end, :)';
end

figure('Name', 'MPC demo', 'NumberTitle', 'off');
subplot(2,1,1);
plot(tl, yl(:,1), 'b-', tl, yl(:,2), 'r-', tl, rl(:,1), 'b:', tl, rl(:,2), 'r:', 'LineWidth', 1.3);
title('MPC power tracking'); ylabel('W, Var'); legend('P','Q','P_{ref}','Q_{ref}','Location','best'); grid on;
subplot(2,1,2);
plot(tl, ul(:,1), 'b-', tl, ul(:,2), 'r-', 'LineWidth', 1.3);
title('MPC current references'); xlabel('t (s)'); ylabel('A'); legend('i_{ld}^*','i_{lq}^*','Location','best'); grid on;
end