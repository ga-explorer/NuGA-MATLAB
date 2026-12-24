function frame = interpolateOrthonormalFrames(frame1, frame2, t)
%INTERPOLATEORTHONORMALFRAMES Turn one orthonormal frame into another one along their rotation planes.
%   F = nuga.linalg.interpolateOrthonormalFrames(F1, F2, t) for n x k frames with orthonormal
%   columns; t = 0 gives F1 and t = 1 gives F2. For a row of T values t the result is
%   n x k x T. For k = n the frames must have the same handedness.
%
%   Example: rotate a plane of R^5 into another plane in 20 steps
%     [A, ~] = qr(randn(5, 2), 0);
%     [B, ~] = qr(randn(5, 2), 0);
%     F = nuga.linalg.interpolateOrthonormalFrames(A, B, linspace(0, 1, 20));
%
%   See also nuga.linalg.MapSequence.rotations.

a = double(frame1);
b = double(frame2);
if ~isequal(size(a), size(b))
    error('nuga:ValueError', 'The frames must have the same shape.');
end
[n, k] = size(a);
if k < n
    % Complete both frames so that the relative map is a rotation that moves as little as possible.
    qa = complement(a);
    qb = complement(b);
    [u, ~, v] = svd(qb.' * qa);
    qb = qb * (u * v.');
    if det([b, qb]) * det([a, qa]) < 0
        w = qb * v(:, end);         % flip the complement direction with the worst alignment
        qb = qb - 2.0 * w * v(:, end).';
    end
    relative = [b, qb] * [a, qa].';
else
    relative = b * a.';
end
rotations = nuga.linalg.MapSequence.rotations(relative);
frame = repmat(a, 1, 1, numel(t));
for i = 1:numel(t)
    for j = 1:rotations.Count
        f = rotations.Maps{j};
        frame(:, :, i) = f.withAngle(t(i) * f.Angle).apply(frame(:, :, i));
    end
end
end

function q = complement(f)
%COMPLEMENT Orthonormal basis of the orthogonal complement of the columns of f.
[q, ~] = qr(f);
q = q(:, size(f, 2) + 1:end);
end
