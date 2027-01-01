function dxdt = inverter_model_red1(t, x, u, p) %#ok<INUSL>
% -------------------------------------------------------------------------
% 14-state model: MBAM reduction 1, limit wc_PLL -> inf (vod_f = v_od).
%
% State  [P Q phi_PLL delta phi_P phi_Q gamma_d gamma_q
%         i_ld i_lq i_od i_oq v_od v_oq]
% Input u and parameter struct p are the same as in inverter_model_mpc.m.
% p.wc_PLL is no longer used.
% -------------------------------------------------------------------------
P       = x(1);   Q       = x(2);
phi_PLL = x(3);   delta   = x(4);
phi_P   = x(5);   phi_Q   = x(6);
gamma_d = x(7);   gamma_q = x(8);
i_ld    = x(9);   i_lq    = x(10);
i_od    = x(11);  i_oq    = x(12);
v_od    = x(13);  v_oq    = x(14);

P_star = u(1);  Q_star = u(2);
V_g    = u(3);  w_g    = u(4);  phi_g = u(5);

Lc = p.Lc + p.Lg;
rc = p.rc + p.rg;

% PLL: the filtered voltage is now v_od itself
w_PLL = p.wn - p.kp_PLL*v_od + p.ki_PLL*phi_PLL;

if strcmp(p.power_ctrl, 'pi')
    i_lq_ref = p.ki_pq*phi_P + p.kp_pq*(P_star - P);
    i_ld_ref = p.ki_pq*phi_Q + p.kp_pq*(Q_star - Q);
else
    i_ld_ref = u(6);
    i_lq_ref = u(7);
end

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

v_id = -w_PLL*p.Lf*i_lq + p.ki_c*gamma_d + p.kp_c*(i_ld_ref - i_ld);
v_iq =  w_PLL*p.Lf*i_ld + p.ki_c*gamma_q + p.kp_c*(i_lq_ref - i_lq);

v_bd = V_g*sin(delta - phi_g);
v_bq = V_g*cos(delta - phi_g);

aw = double(strcmp(p.power_ctrl, 'pi') && ~sat);

di_ld = (1/p.Lf)*(-p.rf*i_ld + v_id - v_od) + w_PLL*i_lq;
di_lq = (1/p.Lf)*(-p.rf*i_lq + v_iq - v_oq) - w_PLL*i_ld;
di_od = (1/Lc)*(-rc*i_od + v_od - v_bd) + w_PLL*i_oq;
di_oq = (1/Lc)*(-rc*i_oq + v_oq - v_bq) - w_PLL*i_od;

dxdt = [ -p.wc*P + 1.5*p.wc*(v_od*i_od + v_oq*i_oq)
         -p.wc*Q + 1.5*p.wc*(v_oq*i_od - v_od*i_oq)
         -v_od
          w_PLL - w_g
          aw*(P_star - P)
          aw*(Q_star - Q)
          i_ld_ref - i_ld
          i_lq_ref - i_lq
          di_ld
          di_lq
          di_od
          di_oq
          (1/p.Cf)*(i_ld - i_od) + w_PLL*v_oq + p.Rd*(di_ld - di_od)
          (1/p.Cf)*(i_lq - i_oq) - w_PLL*v_od + p.Rd*(di_lq - di_oq) ];
end