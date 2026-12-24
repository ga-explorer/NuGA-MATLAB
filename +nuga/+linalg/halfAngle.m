function [c, s] = halfAngle(cosine, sine)
%HALFANGLE Cosine and sine of t/2 for t in [0, 2 pi) given by its cosine and sine.
%   [c, s] = nuga.linalg.halfAngle(cosine, sine) works element by element and has no
%   cancellation: the larger one of c and s comes from a square root and the other one from
%   sin(t) = 2 c s.
%
%   See also nuga.linalg.angleBetween.

cosine = double(cosine);
sine = double(sine);
large = sqrt(0.5 * (1.0 + abs(cosine)));
small = sine ./ (2.0 * large);
c = small;                          % for cos(t) < 0, |s| is the larger one
s = large;
k = cosine >= 0;
signs = ones(size(cosine));
signs(sine < 0) = -1.0;
c(k) = signs(k) .* large(k);
s(k) = signs(k) .* small(k);
end
