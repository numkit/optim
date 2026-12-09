// embedded_fminsearch.cpp — fminsearch (Nelder-Mead simplex) as embedded `.m`.

#include "optim_internal.hpp"

namespace numkit::optim::detail {

namespace {

const char *kFminsearchMSource = R"NKM(
function [x, fval, exitflag, output] = fminsearch(fn, x0, tol, varargin)
  if ~(strcmp(class(fn), 'function_handle') || iscell(fn))
    error('numkit:fminsearch:fnType', 'fminsearch: 1st argument must be a function handle');
  end
  n = numel(x0);
  if n == 0
    error('numkit:fminsearch:badX0', 'fminsearch: x0 must be non-empty');
  end
  if nargin > 3
    extra = varargin;
  else
    extra = {};
  end
  tolX = 1e-4;
  tolFun = 1e-4;
  maxIter = 200 * n;
  maxFunEvals = 200 * n;
  if nargin >= 3 && isstruct(tol)
    if isfield(tol, 'TolX') && ~isempty(tol.TolX), tolX = tol.TolX; end
    if isfield(tol, 'TolFun') && ~isempty(tol.TolFun), tolFun = tol.TolFun; end
    if isfield(tol, 'MaxIter') && ~isempty(tol.MaxIter), maxIter = tol.MaxIter; end
    if isfield(tol, 'MaxFunEvals') && ~isempty(tol.MaxFunEvals), maxFunEvals = tol.MaxFunEvals; end
  elseif nargin >= 3 && ~isempty(tol) && isnumeric(tol) && tol > 0
    tolX = tol;
    tolFun = tol;
  end
  [best, it, fcount] = NUMKIT_nelder_mead(fn, reshape(x0, 1, n), n, tolX, tolFun, maxIter, maxFunEvals, extra);
  if size(x0, 1) == 1
    x = best;
  else
    x = best';
  end
  fval = NUMKIT_nm_eval(fn, x, extra);
  exitflag = 1;
  output = struct('iterations', it, 'funcCount', fcount, 'algorithm', 'Nelder-Mead simplex direct search', 'message', 'Optimization terminated.');
end

function s = NUMKIT_nm_eval(fn, pt, extra)
  if isempty(extra)
    v = fn(pt);
  else
    v = fn(pt, extra{:});
  end
  s = v(1);
end

function [best, it, fcount] = NUMKIT_nelder_mead(fn, x0, n, tolX, tolFun, maxIter, maxFunEvals, extra)
  refl = 1; expd = 2; conr = 0.5; shrk = 0.5;
  S = zeros(n+1, n); fv = zeros(n+1, 1);
  S(1,:) = x0; fv(1) = NUMKIT_nm_eval(fn, x0, extra);
  fcount = 1;
  for i = 2:(n+1)
    S(i,:) = x0;
    xi = x0(i-1);
    if xi ~= 0, S(i, i-1) = 1.05*xi; else, S(i, i-1) = 0.00025; end
    fv(i) = NUMKIT_nm_eval(fn, S(i,:), extra);
    fcount = fcount + 1;
  end
  it = 0;
  for k = 1:maxIter
    [fv, ord] = sort(fv);
    S = S(ord, :);
    fspread = fv(n+1) - fv(1);
    df = abs(S(2:(n+1),:) - S(1,:));
    xspread = max(df(:));
    if fspread <= tolFun && xspread <= tolX, break; end
    if fcount >= maxFunEvals, break; end
    it = k;
    centroid = sum(S(1:n,:), 1) / n;
    worst = S(n+1,:);
    xr = centroid + refl*(centroid - worst);
    fxr = NUMKIT_nm_eval(fn, xr, extra);
    fcount = fcount + 1;
    if fxr < fv(1)
      xe = centroid + expd*(xr - centroid);
      fxe = NUMKIT_nm_eval(fn, xe, extra);
      fcount = fcount + 1;
      if fxe < fxr
        S(n+1,:) = xe; fv(n+1) = fxe;
      else
        S(n+1,:) = xr; fv(n+1) = fxr;
      end
    elseif fxr < fv(n)
      S(n+1,:) = xr; fv(n+1) = fxr;
    else
      outside = fxr < fv(n+1);
      if outside, base = xr; else, base = S(n+1,:); end
      xc = centroid + conr*(base - centroid);
      fxc = NUMKIT_nm_eval(fn, xc, extra);
      fcount = fcount + 1;
      if outside, fcmp = fxr; else, fcmp = fv(n+1); end
      if fxc <= fcmp
        S(n+1,:) = xc; fv(n+1) = fxc;
      else
        for i = 2:(n+1)
          S(i,:) = S(1,:) + shrk*(S(i,:) - S(1,:));
          fv(i) = NUMKIT_nm_eval(fn, S(i,:), extra);
          fcount = fcount + 1;
        end
      end
    end
  end
  [fv, ord] = sort(fv);
  S = S(ord, :);
  best = S(1,:);
end
)NKM";

} // namespace

void registerEmbeddedFminsearch(PluginContext &ctx)
{
    ctx.registerBuiltinMSource(keel::StringRef(kFminsearchMSource));
}

} // namespace numkit::optim::detail
