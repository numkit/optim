// embedded_fmincon_a.cpp — fmincon entry point and objective/constraint helpers.
// Parity with the reference engine fmincon is on the SOLUTION (local minimiser).

#include "optim_internal.hpp"

namespace numkit::optim::detail {

namespace {

const char *kFminconAMSource = R"NKM(
function [x, fval, exitflag] = fmincon(fn, x0, A, b, Aeq, beq, lb, ub, nonlcon, varargin)
  if nargin < 2
    error('numkit:fmincon:nargin', 'fmincon requires at least 2 input arguments');
  end
  if ~(strcmp(class(fn), 'function_handle') || iscell(fn))
    error('numkit:fmincon:fnType', 'fmincon: 1st argument must be a function handle');
  end
  n = numel(x0);
  if nargin < 3, A = []; end
  if nargin < 4, b = []; end
  if nargin < 5, Aeq = []; end
  if nargin < 6, beq = []; end
  if nargin < 7, lb = []; end
  if nargin < 8, ub = []; end
  if nargin < 9, nonlcon = []; end
  isRow = (size(x0, 1) == 1);
  x = reshape(x0, n, 1);
  [x, fval] = NUMKIT_fc_sqp(fn, x, n, isRow, A, b, Aeq, beq, lb, ub, nonlcon);
  if isRow
    x = x.';
  end
  exitflag = 1;
end

function f = NUMKIT_fc_obj(fn, x, n, isRow)
  if isRow
    v = fn(reshape(x, 1, n));
  else
    v = fn(reshape(x, n, 1));
  end
  f = v(1);
end

function g = NUMKIT_fc_grad(fn, x, n, isRow)
  g = zeros(n, 1);
  c = eps ^ (1/3);
  for i = 1:n
    h = c * max(abs(x(i)), 1);
    xp = x; xp(i) = xp(i) + h;
    xm = x; xm(i) = xm(i) - h;
    g(i) = (NUMKIT_fc_obj(fn, xp, n, isRow) - NUMKIT_fc_obj(fn, xm, n, isRow)) / (2*h);
  end
end

function [cv, ev] = NUMKIT_fc_nleval(nonlcon, x, n, isRow)
  if isRow
    [c, ceq] = nonlcon(reshape(x, 1, n));
  else
    [c, ceq] = nonlcon(reshape(x, n, 1));
  end
  cv = reshape(c, numel(c), 1);
  ev = reshape(ceq, numel(ceq), 1);
end

function [cv, ev, Jc, Jceq] = NUMKIT_fc_nljac(nonlcon, x, n, isRow)
  [cv, ev] = NUMKIT_fc_nleval(nonlcon, x, n, isRow);
  mc = numel(cv); me = numel(ev);
  Jc = zeros(mc, n); Jceq = zeros(me, n);
  d = eps ^ (1/3);
  for i = 1:n
    h = d * max(abs(x(i)), 1);
    xp = x; xp(i) = xp(i) + h;
    xm = x; xm(i) = xm(i) - h;
    [cp, ep] = NUMKIT_fc_nleval(nonlcon, xp, n, isRow);
    [cm, em] = NUMKIT_fc_nleval(nonlcon, xm, n, isRow);
    if mc > 0, Jc(:, i) = (cp - cm) / (2*h); end
    if me > 0, Jceq(:, i) = (ep - em) / (2*h); end
  end
end

function phi = NUMKIT_fc_merit(fn, x, n, isRow, nonlcon, mu)
  phi = NUMKIT_fc_obj(fn, x, n, isRow);
  if ~isempty(nonlcon)
    [cv, ev] = NUMKIT_fc_nleval(nonlcon, x, n, isRow);
    if ~isempty(cv), phi = phi + mu * sum(max(0, cv)); end
    if ~isempty(ev), phi = phi + mu * sum(abs(ev)); end
  end
end
)NKM";

} // namespace

void registerEmbeddedFminconA(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(keel::StringRef(kFminconAMSource));
}

} // namespace numkit::optim::detail
