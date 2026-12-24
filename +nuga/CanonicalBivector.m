classdef CanonicalBivector < nuga.QuadraticBivector
    %CANONICALBIVECTOR A bivector of a diagonal metric diag(eta) (eta in {-1, 0, +1}).
    %   Port of nuga.bivectors.canonical.CanonicalBivector.
    %
    %   The canonical planes write the bivector as a sum of weighted 2-blades. With
    %   L = C*diag(eta) the generator of the bivector and S = L^2:
    %     - definite metrics, and n <= 3, use the Euclidean Schur planes of C;
    %     - a non-degenerate indefinite metric uses the eigenspaces of S, which are
    %       L-invariant and mutually M-orthogonal (tryDecomposeSpectral, O(n^3));
    %     - a degenerate metric uses the spectral projectors of S, with a separate treatment
    %       of its nilpotent part (tryDecomposeMetricCommuting);
    %     - the Euclidean planes are the last resort. They sum to the bivector but need not
    %       commute, which is reported with the warning nuga:NumericalAccuracyWarning.
    %
    %   CanonicalPlaneList is a struct array with fields U1, U2 (orthonormal column vectors)
    %   and W (signed weight). The module helpers of bivectors/canonical.py are Static, Hidden
    %   methods; where Python returns None they return [] (plane lists are struct arrays,
    %   possibly empty, so isstruct tells the two apart).

    properties (Constant, Hidden)
        REL = 1e-9
        MACHINE_EPSILON = 2.220446049250313e-16
        EPS = 5e-324
    end

    properties (Dependent)
        CanonicalPlaneList   % struct array U1, U2, W (cached)
    end

    properties (Hidden, Transient, SetAccess = protected)
        PlanesCache = []   % [] until computed, then a (possibly empty) struct array
    end

    methods
        function obj = CanonicalBivector(varargin)
            %CANONICALBIVECTOR Bivector of a canonical (diagonal) space from a (nearly) skew coefficient matrix.
            obj@nuga.QuadraticBivector(varargin{:});
        end

        function planes = get.CanonicalPlaneList(obj)
            if ~isstruct(obj.PlanesCache)
                obj.PlanesCache = obj.computeCanonicalPlanes();
            end
            planes = obj.PlanesCache;
        end

        function out = getInvariantSubspaces(obj)
            %GETINVARIANTSUBSPACES The canonical planes as weighted 2-blades (cell array).
            out = obj.enumerateCanonicalPlanes();
        end

        function out = getCommutingSubspaces(obj)
            %GETCOMMUTINGSUBSPACES The canonical planes as weighted 2-blades (cell array).
            out = obj.enumerateCanonicalPlanes();
        end

        function out = decomposeToBlades(obj)
            %DECOMPOSETOBLADES The canonical planes as weighted 2-blades (cell array).
            out = obj.enumerateCanonicalPlanes();
        end
    end

    methods (Hidden)
        function invalidateCaches(obj)
            %INVALIDATECACHES Also drop the canonical planes.
            invalidateCaches@nuga.QuadraticBivector(obj);
            obj.PlanesCache = [];
        end

        function planes = computeCanonicalPlanes(obj)
            %COMPUTECANONICALPLANES Metric-commuting planes (Euclidean Schur planes as fallback), canonicalised.
            space = obj.BaseSpace;
            c = nuga.kernels.Linalg.enforceSkewSymmetry(obj.CoefficientsMatrix);
            cNorm = norm(c, 'fro');
            if ~isfinite(cNorm)
                error('nuga:RuntimeError', 'Bivector coefficients contain NaN or infinity.');
            end
            if cNorm == 0.0
                planes = nuga.CanonicalBivector.emptyPlanes();
                return;
            end
            useEuclideanForm = space.Dimensions <= 3 || space.IsPositiveDefinite || space.IsNegativeDefinite;
            if useEuclideanForm
                raw = nuga.kernels.Linalg.skewPlanes(c);
            else
                eta = space.MetricMatrixDiagonal;
                raw = [];
                if ~space.IsDegenerate
                    raw = nuga.CanonicalBivector.tryDecomposeSpectral(c, eta, cNorm);
                end
                if ~isstruct(raw)
                    raw = nuga.CanonicalBivector.tryDecomposeMetricCommuting(c, eta, cNorm);
                end
                if ~isstruct(raw)
                    raw = nuga.kernels.Linalg.skewPlanes(c);
                end
                l = nuga.CanonicalBivector.scaleColumns(c, eta);
                lNorm = max(norm(l, 'fro'), nuga.CanonicalBivector.EPS);
                if ~nuga.CanonicalBivector.verifyInvariantCommuting(l, raw, eta, lNorm)
                    warning('nuga:NumericalAccuracyWarning', ['This bivector has no decomposition into ' ...
                        'mutually commuting real blades in this metric (or it could not be computed): the ' ...
                        'returned blades sum to the bivector but do not commute, so the product of their ' ...
                        'exponentials differs from its exponential.']);
                end
            end
            planes = nuga.CanonicalBivector.canonicalizePlanes(raw, cNorm);
        end

        function out = enumerateCanonicalPlanes(obj)
            %ENUMERATECANONICALPLANES The canonical planes as subspaces weighted by W (cell array).
            planes = obj.CanonicalPlaneList;
            out = cell(1, numel(planes));
            for p = 1:numel(planes)
                out{p} = obj.BaseSpace.subspace([planes(p).U1, planes(p).U2], planes(p).W, true);
            end
        end
    end

    methods (Static, Hidden)
        function planes = emptyPlanes()
            %EMPTYPLANES Empty plane list (struct array with fields U1, U2, W).
            planes = struct('U1', {}, 'U2', {}, 'W', {});
        end

        function r = scaleColumns(a, d)
            %SCALECOLUMNS a * diag(d): column j of a times d(j).
            r = double(a) .* reshape(d, 1, []);
        end

        function plane = tryOrthonormalPlane(a, b, weight, rel)
            %TRYORTHONORMALPLANE Orthonormal (e1, e2) of span{a, b} with the weight of a^b, or [] (None).
            a = a(:);
            b = b(:);
            plane = [];
            aNorm = norm(a);
            if ~(aNorm > 0.0) || ~isfinite(aNorm)
                return;
            end
            e1 = a / aNorm;
            bNorm = max(norm(b), nuga.CanonicalBivector.EPS);
            perp = b - (e1.' * b) * e1;
            perp = perp - (e1.' * perp) * e1;
            rho = norm(perp);
            if ~(rho > rel * bNorm)
                return;
            end
            plane = struct('U1', e1, 'U2', perp / rho, 'W', weight * aNorm * rho);
        end

        function result = canonicalizePlanes(planes, cNorm)
            %CANONICALIZEPLANES Drop negligible planes and orthonormalise the others.
            rel = nuga.CanonicalBivector.REL;
            floorW = rel * cNorm;
            result = nuga.CanonicalBivector.emptyPlanes();
            for p = 1:numel(planes)
                u1 = planes(p).U1;
                u2 = planes(p).U2;
                weight = planes(p).W;
                if ~isfinite(weight)
                    error('nuga:RuntimeError', 'Canonical plane weight is NaN or infinity.');
                end
                if abs(weight) <= floorW
                    continue;
                end
                plane = nuga.CanonicalBivector.tryOrthonormalPlane(u1, u2, weight, rel);
                if isstruct(plane)
                    result(end + 1) = plane; %#ok<AGROW>
                    continue;
                end
                wedgeNorm = abs(weight) * norm(u1) * norm(u2);
                if wedgeNorm > floorW
                    error('nuga:RuntimeError', 'Canonical plane could not be orthonormalised above round-off.');
                end
            end
        end

        function [ok, planes] = tryAddRankTwoPlane(block, cNorm, planes)
            %TRYADDRANKTWOPLANE Append the plane of a rank-2 block (ok = true; nothing for rank 0), ok = false otherwise.
            %   (Python appends to its list argument; here the extended struct array is returned.)
            [u, sm, ~] = svd(block);
            s = sm(sub2ind(size(sm), 1:min(size(sm)), 1:min(size(sm))));
            rank = sum(s > 1e-9 * cNorm);
            if rank == 0
                ok = true;
                return;
            end
            if rank ~= 2
                ok = false;
                return;
            end
            p = u(:, 1);
            q = u(:, 2);
            planes(end + 1) = struct('U1', p, 'U2', q, 'W', p.' * (block * q));
            ok = true;
        end

        function [w, v] = jacobiEigen(symmetric)
            %JACOBIEIGEN Cyclic Jacobi eigen-decomposition: eigenvalues w (diagonal, unsorted) and vectors v.
            n = size(symmetric, 1);
            a = double(symmetric);
            v = eye(n);
            for sweep = 1:100
                if sum(triu(a, 1) .^ 2, 'all') <= 1e-300
                    break;
                end
                for p = 1:n
                    for q = p + 1:n
                        if a(p, q) == 0.0
                            continue;
                        end
                        theta = (a(q, q) - a(p, p)) / (2.0 * a(p, q));
                        if theta >= 0.0
                            sgn = 1.0;
                        else
                            sgn = -1.0;
                        end
                        if abs(theta) > 1e150
                            t = 0.5 / theta;   % theta^2 would overflow
                        else
                            t = sgn / (abs(theta) + sqrt(theta * theta + 1.0));
                        end
                        c = 1.0 / sqrt(t * t + 1.0);
                        s = t * c;
                        akp = a(:, p);
                        akq = a(:, q);
                        a(:, p) = c * akp - s * akq;
                        a(:, q) = s * akp + c * akq;
                        apk = a(p, :);
                        aqk = a(q, :);
                        a(p, :) = c * apk - s * aqk;
                        a(q, :) = s * apk + c * aqk;
                        vkp = v(:, p);
                        vkq = v(:, q);
                        v(:, p) = c * vkp - s * vkq;
                        v(:, q) = s * vkp + c * vkq;
                    end
                end
            end
            w = a(1:n + 1:end).';
        end

        function planes = nullBlockPlanes(c0, eta, cNorm)
            %NULLBLOCKPLANES Planes of the block of C on the nilpotent part of L^2, or [] (None) on failure.
            rel = nuga.CanonicalBivector.REL;
            planes = nuga.CanonicalBivector.emptyPlanes();
            [u0, s0m, ~] = svd(c0);
            s0 = s0m(sub2ind(size(s0m), 1:min(size(s0m)), 1:min(size(s0m))));
            rank0 = sum(s0 > rel * cNorm);
            if rank0 == 0
                return;
            end
            if rank0 == 2
                p = u0(:, 1);
                q = u0(:, 2);
                planes(end + 1) = struct('U1', p, 'U2', q, 'W', p.' * (c0 * q));
                return;
            end
            g0 = nuga.CanonicalBivector.scaleColumns(c0, eta);
            [gu, gsm, ~] = svd(g0);
            gs = gsm(sub2ind(size(gsm), 1:min(size(gsm)), 1:min(size(gsm))));
            if isempty(gs)
                gMax = 0.0;
            else
                gMax = max(gs);
            end
            k = sum(gs > rel * gMax);
            if k > 0
                hb = gu(:, 1:k);
                uc = hb.' * g0;
                etaInv = zeros(numel(eta), 1);
                etaInv(eta ~= 0.0) = 1.0 ./ eta(eta ~= 0.0);      % pseudo-inverse of diag(eta)
                gram = (uc .* etaInv.') * uc.';
                [lam, q] = nuga.CanonicalBivector.jacobiEigen(gram);
                lambdaMax = max(abs(lam));
                if any(abs(lam) <= rel * lambdaMax)
                    planes = [];
                    return;
                end
                sq = sqrt(abs(lam));
                t = q .* sq.';
                s = q.' ./ sq;
                heads = hb * t;
                uMatrix = uc.' * s.';
                partners = etaInv .* uMatrix;
                for j = 1:k
                    h = heads(:, j);
                    v = partners(:, j);
                    hNorm = norm(h);
                    plane = nuga.CanonicalBivector.tryOrthonormalPlane(h / hNorm, v, hNorm, rel);
                    if ~isstruct(plane)
                        planes = [];
                        return;
                    end
                    planes(end + 1) = plane; %#ok<AGROW>
                end
            end
            remainder = c0 - nuga.CanonicalBivector.planeSum(planes, size(c0, 1));
            if norm(nuga.CanonicalBivector.scaleColumns(remainder, eta), 'fro') > 1e-9 * cNorm
                planes = [];
                return;
            end
            planes = [planes, nuga.kernels.Linalg.skewPlanes(remainder)];
        end

        function c = planeSum(planes, n)
            %PLANESUM Skew matrix sum_i w_i*(u1_i*u2_i' - u2_i*u1_i') of a plane list in R^n.
            if isempty(planes)
                c = zeros(n, n);
                return;
            end
            half = ([planes.U1] .* [planes.W]) * [planes.U2].';
            c = half - half.';
        end

        function tf = verifyInvariantCommuting(l, planes, eta, lNorm)
            %VERIFYINVARIANTCOMMUTING Planes L-invariant, their generators commuting and trace-orthogonal.
            %   The generator of a plane is G = A*B' with A = [u1, u2] and
            %   B = w*diag(eta)*[u2, -u1]. All products G_i*G_j reduce to the 2-by-2 blocks
            %   K_ij = B_i'*A_j, computed here at once for all pairs, and the commutator norm
            %   follows from thin QR factors, so no n-by-n product is formed per pair.
            m = numel(planes);
            if m == 0
                tf = true;
                return;
            end
            u1 = [planes.U1];
            u2 = [planes.U2];
            w = [planes.W];
            n = size(u1, 1);
            A = reshape([u1; u2], n, 2 * m);                         % columns u1, u2 of plane 1, 2, ...
            B = reshape([(eta .* u2) .* w; -(eta .* u1) .* w], n, 2 * m);
            % Invariance: L*u stays in span{u1, u2}.
            lA = l * A;
            tf = false;
            for i = 1:m
                a = A(:, 2 * i - 1:2 * i);
                lq = lA(:, 2 * i - 1:2 * i);
                if norm(lq - a * (a.' * lq), 'fro') > 1e-8 * lNorm
                    return;
                end
            end
            limit = 1e-8 * lNorm * lNorm;
            K = B.' * A;
            for i = 1:m
                ii = 2 * i - 1:2 * i;
                for j = i + 1:m
                    jj = 2 * j - 1:2 * j;
                    kij = K(ii, jj);
                    kji = K(jj, ii);
                    if abs(trace(kij * kji)) > limit
                        return;
                    end
                    if norm(A(:, ii) * kij * B(:, jj).' - A(:, jj) * kji * B(:, ii).', 'fro') > limit
                        return;
                    end
                end
            end
            tf = true;
        end

        function q = orthonormalColumns(a, rel)
            %ORTHONORMALCOLUMNS Orthonormal basis of the column span (rank cut at rel*sigma_1).
            if nargin < 2
                rel = 1e-10;
            end
            q = zeros(size(a, 1), 0);
            if isempty(a)
                return;
            end
            [u, sm, ~] = svd(a, 'econ');
            s = nuga.GrassmannSubspace.diagOf(sm);
            if s(1) > 0.0
                q = u(:, s > rel * s(1));
            end
        end

        function r = metricOrthogonalComplementIn(w, b, eta)
            %METRICORTHOGONALCOMPLEMENTIN Vectors of span(w) M-orthogonal to span(b), orthonormal columns.
            cross = b.' * (eta .* w);
            if isempty(cross)
                r = w;
                return;
            end
            [~, sm, v] = svd(cross);
            s = nuga.GrassmannSubspace.diagOf(sm);
            rnk = sum(s > 1e-10 * max(s(1), nuga.CanonicalBivector.EPS));
            r = nuga.CanonicalBivector.orthonormalColumns(w * v(:, rnk + 1:end));
        end

        function block = metricProjectedBlock(c, b, eta)
            %METRICPROJECTEDBLOCK P*C*P' with P = B*inv(B'*M*B)*B'*M, the M-orthogonal projector on span(B).
            mb = eta .* b;
            P = b * ((b.' * mb) \ mb.');
            block = P * c * P.';
        end

        function planes = tryDecomposeSpectral(c, eta, cNorm)
            %TRYDECOMPOSESPECTRAL Invariant planes for a non-degenerate diagonal metric, or [] on failure.
            %   L = C*M is M-skew, so S = L^2 is M-self-adjoint and commutes with L. The
            %   generalized eigenspaces of S are L-invariant and M-orthogonal, so C splits into
            %   their components. Inside an eigenspace of a real eigenvalue mu ~= 0, any v with
            %   <v, v> ~= 0 spans the invariant plane {v, L*v}, and the M-orthogonal complement of
            %   that plane is invariant again, which splits repeated (isoclinic) eigenvalues.
            %   A complex pair of eigenvalues (only for p, q >= 2) has no real commuting
            %   decomposition: its block is cut into Euclidean planes and the caller warns.
            planes = [];
            n = size(c, 1);
            l = nuga.CanonicalBivector.scaleColumns(c, eta);
            s = l * l;
            sScale = norm(s, 2);
            if ~(sScale > 0.0)                      % L^2 = 0: a single nilpotent block
                kernel = eye(n);
                rest = zeros(n, 0);
            else
                % Jordan blocks of S at 0 are perturbed like sqrt(eps), hence the wide threshold.
                [z, ev] = nuga.CanonicalBivector.orderedSchur(s, @(e) abs(e) <= 1e-7 * sScale);
                kernel = z(:, 1:ev);
                if ev > 0
                    rest = nuga.CanonicalBivector.metricOrthogonalComplementIn(eye(n), kernel, eta);
                else
                    rest = eye(n);
                end
                if size(kernel, 2) + size(rest, 2) ~= n
                    return;
                end
            end
            found = nuga.CanonicalBivector.emptyPlanes();
            if ~isempty(rest)
                a = rest.' * s * rest;              % S restricted to its invariant subspace
                [vectors, D] = eig(a);
                values = diag(D);
                tol = 1e-8 * sScale;
                isReal = abs(imag(values)) <= tol;
                [ok, groups] = nuga.CanonicalBivector.pairRealEigenvalues(values, isReal, tol);
                if ~ok
                    return;
                end
                for g = 1:numel(groups)
                    space = nuga.CanonicalBivector.realEigenspace(l, s, a, rest, values, vectors, groups{g}, tol, sScale);
                    [ok, found] = nuga.CanonicalBivector.splitEigenspace(c, l, eta, cNorm, space, found);
                    if ~ok
                        return;
                    end
                end
                open = find(~isReal);
                while ~isempty(open)
                    e = values(open(1));
                    near = min(abs(values(open) - e), abs(values(open) - conj(e))) <= max(tol, 1e-8 * abs(e));
                    vecs = rest * vectors(:, open(near));
                    basis = nuga.CanonicalBivector.orthonormalColumns([real(vecs), imag(vecs)]);
                    block = nuga.CanonicalBivector.metricProjectedBlock(c, basis, eta);
                    found = [found, nuga.kernels.Linalg.skewPlanes(block)]; %#ok<AGROW>
                    open = open(~near);
                end
            end
            if ~isempty(kernel)                     % nilpotent part
                block = nuga.CanonicalBivector.metricProjectedBlock(c, kernel, eta);
                [ok, found] = nuga.CanonicalBivector.tryAddRankTwoPlane(block, cNorm, found);
                if ~ok
                    found = [found, nuga.kernels.Linalg.skewPlanes(block)];
                end
            end
            if norm(c - nuga.CanonicalBivector.planeSum(found, n), 'fro') <= 1e-9 * cNorm
                planes = found;
            end
        end

        function [z, count] = orderedSchur(a, selector)
            %ORDEREDSCHUR Orthogonal z whose first count columns span the invariant subspace of the
            %   eigenvalues chosen by the function handle selector (applied to a complex column).
            [z, t] = schur(a, 'real');
            select = selector(ordeig(t));
            count = sum(select);
            if count > 0 && count < size(a, 1)
                z = ordschur(z, t, select);
            end
        end

        function [ok, groups] = pairRealEigenvalues(values, isReal, tol)
            %PAIRREALEIGENVALUES Groups (index columns) of equal real eigenvalues of S.
            %   They come in pairs (v and L*v share one), so the sorted values are paired first,
            %   and pairs with equal centres (isoclinic eigenvalues) are merged.
            groups = {};
            index = find(isReal);
            ok = mod(numel(index), 2) == 0;
            if ~ok || isempty(index)
                return;
            end
            [~, order] = sort(real(values(index)));
            pairs = reshape(index(order), 2, []);
            centres = mean(reshape(real(values(pairs)), 2, []), 1);
            for p = 1:size(pairs, 2)
                if ~isempty(groups) && abs(centres(p) - mean(real(values(groups{end})))) <= max(tol, 1e-8 * abs(centres(p)))
                    groups{end} = [groups{end}; pairs(:, p)];
                else
                    groups{end + 1} = pairs(:, p); %#ok<AGROW>
                end
            end
        end

        function space = realEigenspace(l, s, a, rest, values, vectors, members, tol, sScale)
            %REALEIGENSPACE Orthonormal basis of the eigenspace of S for one group of real eigenvalues.
            %   Nearly parallel eigenvectors (S far from normal) are completed with L*v, and
            %   otherwise replaced by the invariant subspace of an ordered real Schur form.
            %   The result has numel(members) columns, or none on failure.
            m = numel(members);
            space = nuga.CanonicalBivector.orthonormalColumns(rest * real(vectors(:, members)));
            if size(space, 2) == m
                return;
            end
            widened = nuga.CanonicalBivector.orthonormalColumns([space, l * space]);
            if size(widened, 2) == m
                image = s * widened;
                if norm(image - widened * (widened.' * image), 'fro') <= 1e-8 * sScale
                    space = widened;
                    return;
                end
            end
            lo = min(real(values(members)));
            hi = max(real(values(members)));
            slack = max(tol, 1e-8 * max(abs(lo), abs(hi)));
            [z, count] = nuga.CanonicalBivector.orderedSchur(a, ...
                @(e) abs(imag(e)) <= tol & real(e) >= lo - slack & real(e) <= hi + slack);
            space = zeros(size(rest, 1), 0);
            if count == m
                space = rest * z(:, 1:count);
            end
        end

        function [ok, planes] = splitEigenspace(c, l, eta, cNorm, space, planes)
            %SPLITEIGENSPACE Peel the invariant planes {v, L*v} off an eigenspace of S.
            ok = false;
            if isempty(space)
                return;
            end
            while size(space, 2) >= 2
                gram = space.' * (eta .* space);
                [vec, lam] = eig(0.5 * (gram + gram.'), 'vector');
                [largest, pick] = max(abs(lam));      % the most non-null direction
                if ~(largest > 1e-10)
                    return;
                end
                v = space * vec(:, pick);
                plane = [v, l * v];
                pg = plane.' * (eta .* plane);
                if ~(abs(pg(1, 1) * pg(2, 2) - pg(1, 2) * pg(2, 1)) > 1e-12 * norm(pg, 'fro') ^ 2)
                    return;
                end
                block = nuga.CanonicalBivector.metricProjectedBlock(c, plane, eta);
                [added, planes] = nuga.CanonicalBivector.tryAddRankTwoPlane(block, cNorm, planes);
                if ~added
                    return;
                end
                space = nuga.CanonicalBivector.metricOrthogonalComplementIn(space, plane, eta);
            end
            ok = isempty(space);                      % a single left-over direction: splitting failed
        end

        function means = clusterValues(values, tolerance)
            %CLUSTERVALUES Means of the groups of sorted values whose consecutive gaps are <= tolerance (column).
            values = sort(values(:));
            groups = {};
            for i = 1:numel(values)
                v = values(i);
                if ~isempty(groups) && abs(v - groups{end}(end)) <= tolerance
                    groups{end}(end + 1) = v;
                else
                    groups{end + 1} = v; %#ok<AGROW>
                end
            end
            means = zeros(numel(groups), 1);
            for g = 1:numel(groups)
                acc = 0;   % Python sum(): sequential from 0
                for i = 1:numel(groups{g})
                    acc = acc + groups{g}(i);
                end
                means(g) = acc / numel(groups{g});
            end
        end

        function planes = tryDecomposeMetricCommuting(c, eta, cNorm)
            %TRYDECOMPOSEMETRICCOMMUTING TryDecomposeMetricCommuting: struct array of planes, or [] (None).
            rel = nuga.CanonicalBivector.REL;
            epsilon = nuga.CanonicalBivector.MACHINE_EPSILON;
            n = size(c, 1);
            identity = eye(n);
            nilpotencyRel = 64.0 * n * epsilon;
            l = nuga.CanonicalBivector.scaleColumns(c, eta);
            s = l * l;
            if n
                sScale = max(max(svd(s)), nuga.CanonicalBivector.EPS);
            else
                sScale = max(0.0, nuga.CanonicalBivector.EPS);
            end
            % Powers of S/sigma_1(S) until the rank stops falling: there the kernel of the power
            % is the whole nilpotent part of S. (The unscaled powers over- or underflow.)
            sUnit = s / sScale;
            power = sUnit;
            [skU, sm, skV] = svd(power);
            r = sum(nuga.GrassmannSubspace.diagOf(sm) > nilpotencyRel);
            for k = 2:n + 1
                power = power * sUnit;
                [nextU, sm, nextV] = svd(power);
                nextRank = sum(nuga.GrassmannSubspace.diagOf(sm) > nilpotencyRel);
                if nextRank == r
                    break;
                end
                r = nextRank;
                skU = nextU;
                skV = nextV;
            end
            kernelOnly = [skV(:, r + 1:end), zeros(n, r)];
            basis = [skV(:, r + 1:end), skU(:, 1:r)];
            basisInverse = nuga.CanonicalBivector.numpyInv(basis);
            p0 = kernelOnly * basisInverse;
            pr = identity - p0;
            nonzeroProjectors = {};
            if r > 0
                sInBasis = basisInverse * s * basis;
                sr = sInBasis(n - r + 1:end, n - r + 1:end);
                coupling = norm(sInBasis(1:n - r, n - r + 1:end), 'fro') + norm(sInBasis(n - r + 1:end, 1:n - r), 'fro');
                if coupling > 1e-8 * sScale
                    planes = [];
                    return;
                end
                srEigenvalues = eig(sr);
                if any(abs(imag(srEigenvalues)) > 1e-7 * sScale)
                    planes = [];
                    return;
                end
                mus = nuga.CanonicalBivector.clusterValues(real(srEigenvalues), rel * sScale);
                for a = 1:numel(mus)
                    lam = mus(a);
                    proj = pr;
                    for b = 1:numel(mus)
                        mu = mus(b);
                        if mu ~= lam
                            proj = (proj * (s - identity * mu)) * (1.0 / (lam - mu));
                        end
                    end
                    nonzeroProjectors{end + 1} = proj; %#ok<AGROW>
                end
            end
            planes = nuga.CanonicalBivector.emptyPlanes();
            for i = 1:numel(nonzeroProjectors)
                proj = nonzeroProjectors{i};
                [ok, planes] = nuga.CanonicalBivector.tryAddRankTwoPlane(proj * c * proj.', cNorm, planes);
                if ~ok
                    planes = [];
                    return;
                end
            end
            nullPlanes = nuga.CanonicalBivector.nullBlockPlanes(p0 * c * p0.', eta, cNorm);
            if ~isstruct(nullPlanes)
                planes = [];
                return;
            end
            planes = [planes, nullPlanes];
            if ~isempty(planes)
                planes = planes(~(abs([planes.W]) <= rel * cNorm));
            end
            residual = c - nuga.CanonicalBivector.planeSum(planes, n);
            if norm(residual, 'fro') > 1e-9 * cNorm
                planes = [];
                return;
            end
            lNorm = max(norm(l, 'fro'), nuga.CanonicalBivector.EPS);
            if ~nuga.CanonicalBivector.verifyInvariantCommuting(l, planes, eta, lNorm)
                planes = [];
            end
        end

        function x = numpyInv(a)
            %NUMPYINV inv(a), raising nuga:LinAlgError('Singular matrix') where numpy.linalg.inv does (exact zero pivot).
            [~, uf] = lu(a);
            if any(diag(uf) == 0)
                error('nuga:LinAlgError', 'Singular matrix');
            end
            x = inv(a);
        end
    end
end
