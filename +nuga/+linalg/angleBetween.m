function angle = angleBetween(u, v)
%ANGLEBETWEEN Angle in [0, pi] between two vectors, accurate also near 0 and pi.
%   angle = nuga.linalg.angleBetween(u, v) uses Kahan's formula
%   2 atan2(|a - b|, |a + b|) with the unit vectors a and b of u and v. The formula
%   acos(a . b) loses half of the digits for nearly parallel vectors.
%
%   Example
%     nuga.linalg.angleBetween([1 0], [1 1e-9])     % 1e-9; acos gives 0
%
%   See also nuga.linalg.halfAngle, nuga.linalg.PlanarRotation.

a = nuga.linalg.DirectedMap.unit(u, 'vector');
b = nuga.linalg.DirectedMap.unit(v, 'vector');
angle = 2.0 * atan2(norm(a - b), norm(a + b));
end
