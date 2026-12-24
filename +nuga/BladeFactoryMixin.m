classdef (Abstract) BladeFactoryMixin < handle
    %BLADEFACTORYMIXIN Blade factories shared by every space class (port of spaces/_factories.py).
    %   The algorithms are identical in the C# Grassmann and generic quadratic-space
    %   classes, so they live here once. The host class provides Dimensions, Tolerances,
    %   scalar(weight), pseudoscalar(weight), basisColumnVectors(indices) and the Hidden
    %   method createSubspace(basis, weight, assumeOrthonormal); they are not declared
    %   here and are reached through obj at run time.
    %
    %   MATLAB-specific input forms:
    %     - blade terms (Python dict {index tuple: coefficient}) are a struct array with
    %       fields Indices (row of 1-based indices) and Value;
    %     - a list of vectors is an n x k matrix (vectors as columns) or a cell array of
    %       vectors;
    %     - the keyword argument weight= is a trailing name-value pair 'Weight', w.

    methods
        function s = subspace(obj, basis, weight, assumeOrthonormal)
            %SUBSPACE Blade from a basis matrix (columns), a cell array of vectors, blade terms or another subspace.
            %   subspace(basis, weight = 1, assumeOrthonormal = false). A struct array of
            %   blade terms goes to subspaceFromBladeTerms; a subspace object is copied with
            %   its basis and weight, taken as orthonormal.
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            if isstruct(basis)
                s = obj.subspaceFromBladeTerms(basis);
                return;
            end
            if isobject(basis) && isprop(basis, 'BasisMatrix') && isprop(basis, 'Weight')
                % Subspace(GrassmannSubspace): same basis and weight, taken as orthonormal
                s = obj.createSubspace(basis.BasisMatrix, basis.Weight, true);
                return;
            end
            if iscell(basis) && ~isempty(basis)
                cols = cell(1, numel(basis));
                for c = 1:numel(basis)
                    cols{c} = nuga.kernels.Utils.asVector(basis{c});
                end
                basis = [cols{:}];
            end
            s = obj.createSubspace(basis, weight, assumeOrthonormal);
        end

        function s = subspaceFromRows(obj, rows, weight, assumeOrthonormal)
            %SUBSPACEFROMROWS Blade spanned by the rows of a k x n matrix.
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            s = obj.subspace(double(rows).', weight, assumeOrthonormal);
        end

        function s = subspaceFromColumns(obj, cols, weight, assumeOrthonormal)
            %SUBSPACEFROMCOLUMNS Blade spanned by the columns of an n x k matrix.
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            s = obj.subspace(double(cols), weight, assumeOrthonormal);
        end

        function s = subspaceFromBladeTerms(obj, bladeTerms)
            %SUBSPACEFROMBLADETERMS A blade from its outer-product coordinates.
            %   bladeTerms is a struct array with fields Indices (1-based indices, sorted
            %   ascending here like the C# IndexSet) and Value. The terms must all have
            %   the same grade and describe a simple blade. Terms with the same index set
            %   are added (insertion order kept).
            n = obj.Dimensions;
            tol = obj.Tolerances.Zero;
            keys = cell(1, 0);
            vals = zeros(1, 0);
            k = -1;
            for t = 1:numel(bladeTerms)
                idx = sort(fix(double(bladeTerms(t).Indices(:).')));
                value = double(bladeTerms(t).Value);
                if abs(value) <= tol
                    continue;
                end
                if ~isempty(idx) && (idx(end) > n || idx(1) < 1)
                    error('nuga:ValueError', 'IndexSet %s contains indices outside the valid range [1, %d].', ...
                        nuga.BladeFactoryMixin.indexTupleText(idx), n);
                end
                grade = numel(idx);
                if k < 0
                    k = grade;
                elseif grade ~= k
                    error('nuga:ValueError', 'Mixed-grade multivectors are not supported. Expected grade %d, found grade %d.', k, grade);
                end
                pos = nuga.BladeFactoryMixin.findKey(keys, idx);
                if pos == 0
                    keys{end + 1} = idx; %#ok<AGROW>
                    vals(end + 1) = 0.0 + value; %#ok<AGROW>
                else
                    vals(pos) = vals(pos) + value;
                end
            end
            if isempty(keys)
                s = obj.scalarZero();
                return;
            end
            if k == 0
                s = obj.scalar(sum(vals));
                return;
            end
            [~, pivot] = max(abs(vals));   % first maximum, like Python max(key=...)
            pivotKey = keys{pivot};
            pS = vals(pivot);
            if abs(pS) <= tol
                s = obj.scalarZero();
                return;
            end
            if k == 1
                v = zeros(n, 1);
                for t = 1:numel(keys)
                    v(keys{t}(1)) = vals(t);
                end
                s = obj.vector(v);
                return;
            end
            if k == n
                s = obj.pseudoscalar(pS);
                return;
            end
            sArr = pivotKey;
            basis = zeros(n, k);
            for c = 1:k
                basis(sArr(c), c) = 1.0;
            end
            for r = 1:n
                if any(sArr == r)
                    continue;
                end
                for c = 1:k
                    sC = sArr(c);
                    tKey = unique([sArr(sArr ~= sC), r]);   % sorted((S - {s_c}) | {r})
                    others = sArr;
                    others(c) = [];
                    j = sum(others < r);
                    if mod((c - 1) - j, 2) == 0
                        sgn = 1.0;
                    else
                        sgn = -1.0;
                    end
                    pos = nuga.BladeFactoryMixin.findKey(keys, tKey);
                    if pos == 0
                        coefficient = 0.0;
                    else
                        coefficient = vals(pos);
                    end
                    basis(r, c) = sgn * coefficient / pS;
                end
            end
            s = obj.subspace(basis, pS, false);
        end

        function s = vector(obj, varargin)
            %VECTOR Grade-1 blade: vector(v), vector(v, weight) or vector(x1, x2, ...) padded with zeros.
            %   A trailing 'Weight', w pair sets the weight (Python keyword weight=). With two
            %   positional arguments the first is taken as the vector when it has more than
            %   one entry; vector(x1, x2) with scalars means the coordinates (x1, x2).
            [args, weight] = nuga.BladeFactoryMixin.splitWeight(varargin, 1.0);
            n = obj.Dimensions;
            if numel(args) == 2 && numel(args{1}) > 1 && isscalar(args{2})
                weight = double(args{2});
                args = args(1);
            end
            if numel(args) == 1 && ~isscalar(args{1})
                v = nuga.kernels.Utils.asVector(args{1});
                if numel(v) ~= n
                    if numel(v) > n
                        error('nuga:RuntimeError', 'Vector dimension (%d) cannot exceed space dimension (%d).', numel(v), n);
                    end
                    v = [v; zeros(n - numel(v), 1)];
                end
            else
                vals = zeros(numel(args), 1);
                for t = 1:numel(args)
                    vals(t) = double(args{t});
                end
                if numel(vals) > n
                    error('nuga:RuntimeError', 'Vector dimension (%d) cannot exceed space dimension (%d).', numel(vals), n);
                end
                v = zeros(n, 1);
                v(1:numel(vals)) = vals;
            end
            nv = norm(v);
            if nv <= obj.Tolerances.Zero
                s = obj.vectorZero();
                return;
            end
            s = obj.subspace(v / nv, weight * nv, true);
        end

        function s = vectorZero(obj)
            %VECTORZERO The zero vector blade (no basis, weight 0).
            s = obj.subspace(zeros(obj.Dimensions, 0), 0.0, true);
        end

        function s = basisSubspace(obj, varargin)
            %BASISSUBSPACE Blade e_i1 ^ e_i2 ^ ... from 1-based indices: basisSubspace(i1, i2, ..., 'Weight', w).
            %   The indices may also be given as one vector.
            [args, weight] = nuga.BladeFactoryMixin.splitWeight(varargin, 1.0);
            indices = zeros(1, 0);
            for t = 1:numel(args)
                indices = [indices, double(args{t}(:).')]; %#ok<AGROW>
            end
            s = obj.subspace(obj.basisColumnVectors(indices), weight, true);
        end

        function list = basisSubspaces(obj, grade)
            %BASISSUBSPACES Every basis blade of a grade (all grades 0..n when omitted), as a 1 x k cell array.
            %   Python yields them from a generator; the order is the same (combinations in
            %   lexicographic order).
            list = cell(1, 0);
            if nargin < 2 || isempty(grade)
                for g = 0:obj.Dimensions
                    list = [list, obj.basisSubspaces(g)]; %#ok<AGROW>
                end
                return;
            end
            n = obj.Dimensions;
            if grade < 0 || grade > n
                return;
            end
            if grade == 0
                list = {obj.scalar()};
            elseif grade == 1
                list = cell(1, n);
                for i = 1:n
                    list{i} = obj.basisSubspace(i);
                end
            elseif grade == n
                list = {obj.pseudoscalar()};
            else
                combos = nchoosek(1:n, grade);
                list = cell(1, size(combos, 1));
                for r = 1:size(combos, 1)
                    list{r} = obj.basisSubspace(combos(r, :));
                end
            end
        end

        function s = bivectorSubspace(obj, v1, v2, weight)
            %BIVECTORSUBSPACE 2-blade spanned by two vectors.
            if nargin < 4 || isempty(weight)
                weight = 1.0;
            end
            s = obj.subspace([nuga.kernels.Utils.asVector(v1), nuga.kernels.Utils.asVector(v2)], weight);
        end

        function s = bivectorSubspace2d(obj, xy)
            %BIVECTORSUBSPACE2D The pseudoscalar xy*e1^e2 of a 2-dimensional space.
            if obj.Dimensions ~= 2
                error('nuga:RuntimeError', 'space must be 2-dimensional');
            end
            s = obj.pseudoscalar(xy);
        end

        function s = bivectorSubspace3d(obj, xy, xz, yz)
            %BIVECTORSUBSPACE3D The 2-blade xy*e1^e2 + xz*e1^e3 + yz*e2^e3 of a 3-dimensional space.
            if obj.Dimensions ~= 3
                error('nuga:RuntimeError', 'space must be 3-dimensional');
            end
            s = obj.hyperplaneFromNormal([yz; -xz; xy]);
        end

        function s = trivector3d(obj, scalar123)
            %TRIVECTOR3D The pseudoscalar scalar123*e1^e2^e3 of a 3-dimensional space.
            if obj.Dimensions ~= 3
                error('nuga:RuntimeError', 'space must be 3-dimensional');
            end
            s = obj.pseudoscalar(scalar123);
        end

        function s = bivectorSubspaceFromMatrix(obj, bivectorMatrix)
            %BIVECTORSUBSPACEFROMMATRIX 2-blade of a simple skew-symmetric matrix (weight * (u v' - v u')).
            n = obj.Dimensions;
            b = nuga.kernels.Utils.asMatrix(bivectorMatrix, n, n);
            if n < 2
                error('nuga:RuntimeError', 'A bivector requires at least two dimensions.');
            end
            if ~nuga.kernels.Utils.isNearSkewSymmetric(b, obj.Tolerances.Zero)
                error('nuga:ValueError', 'Bivector matrix must be skew-symmetric.');
            end
            upper = abs(triu(b, 1));
            % first maximum in column-major scan order, like the C# loop
            [~, p] = max(upper(:));
            [r, c] = ind2sub(size(upper), p);
            maxVal = upper(r, c);
            if maxVal <= obj.Tolerances.Zero
                s = obj.basisSubspace(1, 2, 'Weight', 0.0);
                return;
            end
            first = b(:, r);
            second = b(:, c);
            first = first / sqrt(nuga.kernels.Utils.dot(first, first));
            for it = 1:2
                second = second - nuga.kernels.Utils.dot(first, second) * first;
            end
            normV = sqrt(nuga.kernels.Utils.dot(second, second));
            if ~(normV > 0.0)
                error('nuga:ValueError', 'Bivector matrix is numerically degenerate.');
            end
            second = second / normV;
            weight = nuga.kernels.Utils.dot(first, b * second);
            residual = b - weight * (first * second.' - second * first.');
            if ~(norm(residual, 'fro') <= max(obj.Tolerances.Geometric, ...
                    64.0 * nuga.kernels.Utils.MACHINE_EPSILON * n) * norm(b, 'fro'))
                error('nuga:ValueError', 'Bivector matrix is not simple (not a 2-blade); it cannot be represented by a subspace.');
            end
            s = obj.subspace([first, second], weight, true);
        end

        function s = hyperplaneFromNormal(obj, normal, weight)
            %HYPERPLANEFROMNORMAL Hyperplane (grade n-1) orthogonal to a normal, weight scaled by |normal|.
            %   The basis is the first n-1 columns of the Householder reflection that maps
            %   the unit normal to +-e_n, with the first column sign-corrected.
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            n = obj.Dimensions;
            normal = nuga.kernels.Utils.asVector(normal, n);
            mag = norm(normal);
            if mag < obj.Tolerances.Zero
                I = eye(n);
                s = obj.subspace(I(:, 1:n - 1), 0.0, true);
                return;
            end
            finalWeight = weight * mag;
            u = normal / mag;
            if u(n) >= 0.0
                sgn = 1.0;
            else
                sgn = -1.0;
            end
            v = u;
            v(n) = v(n) + sgn;
            vsq = v.' * v;
            h = eye(n) - (2.0 / vsq) * (v * v.');
            basis = h(:, 1:n - 1);
            if n > 1
                basis(:, 1) = basis(:, 1) * sgn;
            end
            s = obj.subspace(basis, finalWeight, true);
        end

        function s = scalarZero(obj)
            %SCALARZERO The zero scalar blade.
            s = obj.scalar(0.0);
        end

        function s = hyperplaneFromEuclideanNormal(obj, normal, weight)
            %HYPERPLANEFROMEUCLIDEANNORMAL Same as hyperplaneFromNormal (kept for API compatibility).
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            s = obj.hyperplaneFromNormal(normal, weight);
        end
    end

    methods (Static, Hidden)
        function [args, weight] = splitWeight(args, defaultWeight)
            %SPLITWEIGHT Remove a trailing 'Weight', w pair from an argument list.
            weight = defaultWeight;
            if numel(args) >= 2 && (ischar(args{end - 1}) || isstring(args{end - 1})) ...
                    && strcmpi(args{end - 1}, 'Weight')
                weight = double(args{end});
                args = args(1:end - 2);
            end
        end

        function pos = findKey(keys, idx)
            %FINDKEY Position of an index set in a cell array of index sets (0 when absent).
            pos = 0;
            for t = 1:numel(keys)
                if isequal(keys{t}, idx)
                    pos = t;
                    return;
                end
            end
        end

        function txt = indexTupleText(idx)
            %INDEXTUPLETEXT Python tuple text of an index set: (1, 3), (2,) or ().
            if isempty(idx)
                txt = '()';
            elseif isscalar(idx)
                txt = sprintf('(%d,)', idx);
            else
                txt = ['(' strjoin(arrayfun(@(x) sprintf('%d', x), idx, 'UniformOutput', false), ', ') ')'];
            end
        end
    end
end
