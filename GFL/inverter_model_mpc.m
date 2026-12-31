function [dxdt, aux] = inverter_model_mpc(t, x, u, p) %#ok<INUSL>
% -------------------------------------------------------------------------
% 15th-order grid-tied inverter model (autonomous in x for a given u).
%
% Inputs
%   t : time (unused, kept so the function works with ode45/ode15s)
%   x : 15x1 state  [P Q vod_f phi_PLL delta phi_P phi_Q gamma_d gamma_q
%                    i_ld i_lq i_od i_oq v_od v_oq]
%   u : 7x1 input vector
%         u(1) P_star     active power command            [W]
%         u(2) Q_star     reactive power command          [Var]
%         u(3) V_grid     grid voltage, L-N peak          [V]
%         u(4) w_grid     grid angular frequency          [rad/s]
%         u(5) phi_grid   grid phase-angle offset (jump)  [rad]
%         u(6) i_ld_ext   d-axis current reference  (only if p.power_ctrl='ext')
%         u(7) i_lq_ext   q-axis current reference  (only if p.power_ctrl='ext')
%   p : parameter struct (see main.m)
%
% Outputs
%   dxdt : 15x1 state derivative
%   aux  : struct with algebraic signals (w_PLL, sat, current refs, v_b)
%
% Because every external signal enters through u, the same function serves
% for (a) event simulation, (b) numerical linearisation (A,B matrices),
% (c) system-identification data generation and (d) an MPC plant.
% -------------------------------------------------------------------------

% --- Unpack states ---
P       = x(1);   Q       = x(2);
vod_f   = x(3);   phi_PLL = x(4);   delta   = x(5);
phi_P   = x(6);   phi_Q   = x(7);
gamma_d = x(8);   gamma_q = x(9);
i_ld    = x(10);  i_lq    = x(11);
i_od    = x(12);  i_oq    = x(13);
v_od    = x(14);  v_oq    = x(15);

% --- Unpack inputs ---
P_star = u(1);  Q_star = u(2);
V_g    = u(3);  w_g    = u(4);  phi_g = u(5);

% Total coupling impedance (inverter coupling inductor + optional grid impedance)
Lc = p.Lc + p.Lg;
rc = p.rc + p.rg;

% --- PLL (Eq. 25) ---
w_PLL = p.wn - p.kp_PLL*vod_f + p.ki_PLL*phi_PLL;

% --- Power controller (Eq. 26-27) or external (MPC) current reference ---
if strcmp(p.power_ctrl, 'pi')
    i_lq_ref = p.ki_pq*phi_P + p.kp_pq*(P_star - P);
    i_ld_ref = p.ki_pq*phi_Q + p.kp_pq*(Q_star - Q);
else
    i_ld_ref = u(6);
    i_lq_ref = u(7);
end

% --- Current limiter (magnitude clamp) + anti-windup flag ---
sat = false;
if p.use_limiter
    I_mag = hypot(i_ld_ref, i_lq_ref);
    if I_mag > p.I_max
        k = p.I_max / I_mag;
        i_ld_ref = k*i_ld_ref;
        i_lq_ref = k*i_lq_ref;
        sat = true;
    end
end

% --- Current controller (Eq. 28-30), ideal VSI ---
v_id = -w_PLL*p.Lf*i_lq + p.ki_c*gamma_d + p.kp_c*(i_ld_ref - i_ld);
v_iq =  w_PLL*p.Lf*i_ld + p.ki_c*gamma_q + p.kp_c*(i_lq_ref - i_lq);

% --- Grid voltage in the PLL (local d-q) frame ---
% delta = angle of local frame w.r.t. the grid-synchronous global frame.
% phi_g shifts the grid phase (phase-angle jump events).
v_bd = V_g*sin(delta - phi_g);
v_bq = V_g*cos(delta - phi_g);

% --- State derivatives ---
dxdt = zeros(15,1);

% Average power (Eq. 20-21)
dxdt(1) = -p.wc*P + 1.5*p.wc*(v_od*i_od + v_oq*i_oq);
dxdt(2) = -p.wc*Q + 1.5*p.wc*(v_oq*i_od - v_od*i_oq);

% PLL (Eq. 22-24); the grid frequency is now an input
dxdt(3) = p.wc_PLL*(v_od - vod_f);
dxdt(4) = -vod_f;
dxdt(5) = w_PLL - w_g;

% Power-controller integrators (frozen while limiter is active = anti-windup,
% and frozen in external-reference mode)
if strcmp(p.power_ctrl, 'pi') && ~sat
    aw = 1;
else
    aw = 0;
end
dxdt(6) = aw*(P_star - P);
dxdt(7) = aw*(Q_star - Q);

% Current-controller integrators
dxdt(8) = i_ld_ref - i_ld;
dxdt(9) = i_lq_ref - i_lq;

% LCL filter and coupling inductor (Eq. 31-35)
di_ld_dt = (1/p.Lf)*(-p.rf*i_ld + v_id - v_od) + w_PLL*i_lq;
di_lq_dt = (1/p.Lf)*(-p.rf*i_lq + v_iq - v_oq) - w_PLL*i_ld;
di_od_dt = (1/Lc)*(-rc*i_od + v_od - v_bd) + w_PLL*i_oq;
di_oq_dt = (1/Lc)*(-rc*i_oq + v_oq - v_bq) - w_PLL*i_od;

dxdt(10) = di_ld_dt;
dxdt(11) = di_lq_dt;
dxdt(12) = di_od_dt;
dxdt(13) = di_oq_dt;
dxdt(14) = (1/p.Cf)*(i_ld - i_od) + w_PLL*v_oq + p.Rd*(di_ld_dt - di_od_dt);
dxdt(15) = (1/p.Cf)*(i_lq - i_oq) - w_PLL*v_od + p.Rd*(di_lq_dt - di_oq_dt);

% --- Auxiliary (algebraic) signals ---
if nargout > 1
    aux.w_PLL    = w_PLL;
    aux.sat      = sat;
    aux.i_ld_ref = i_ld_ref;
    aux.i_lq_ref = i_lq_ref;
    aux.v_bd     = v_bd;
    aux.v_bq     = v_bq;
end

end
