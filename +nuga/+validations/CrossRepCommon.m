classdef CrossRepCommon
    %CROSSREPCOMMON Shared helpers of the cross-representation evaluators (port of validations/cross_rep_common.py).
    %   The cross-representation evaluators compare the Canonical and Sylvester representations
    %   (and, for the Euclidean family, the Witt one) against a reference representation of the
    %   same metric, transporting inputs and outputs through the coordinate frame that relates
    %   them. Every helper is a direct port of the private helper of the same name in the C#
    %   evaluators. The classes of the module are separate files: nuga.validations.CoordinateFrame,
    %   PerSpaceStatistics, CrossRepresentationEvaluatorBase and CheckRecorder.
    %
    %   Mappings (see PORTING_CONVENTIONS.md):
    %     - index tuples are 1-based row vectors; combinations(n, k) returns them as matrix rows;
    %     - blade-term dictionaries (plucker_terms) are struct arrays (Indices, Value);
    %     - eigenspace dictionaries are struct arrays (Eigenvalue, Subspace);
    %     - the "worst value per check" dictionaries are containers.Map (char -> double) handles,
    %       made by worstTable(); their keys iterate in sorted order, not in insertion order;
    %     - Python None is [] (tryReference, safeCall, attempt).
    %   MATLAB-only: a callable that returns nothing (a void method) is accepted wherever Python
    %   calls a lambda whose value is ignored or None (attempt, threw, safeCall).

    properties (Constant)
        DISPLAY_TOLERANCE = 1e-7
        MACHINE_EPSILON = 2.0 ^ -52
        IDENTITY_FRAME = nuga.validations.CoordinateFrame([])   % the identity CoordinateFrame
    end

    % =========================================================== comparison helpers
    methods (Static)
        function r = relativeDeviation(actual, expected)
            %RELATIVEDEVIATION norm(actual - expected) / max(1, norm(expected)) (0 exactly when identical).
            %   Scalars compare as |a - e| / max(1, |e|); arrays of different shapes give Inf
            %   (a row and a column of the same length count as the same 1-D shape).
            if isscalar(actual)
                if numel(expected) ~= 1
                    error('nuga:TypeError', 'only length-1 arrays can be converted to Python scalars');
                end
                a = double(actual);
                e = double(expected);
                r = abs(a - e) / max(1.0, abs(e));
                return;
            end
            a = double(actual);
            e = double(expected);
            if ~nuga.validations.CrossRepCommon.sameShape(a, e)
                r = Inf;
                return;
            end
            r = norm(a(:) - e(:)) / max(1.0, norm(e(:)));
        end

        function r = bitMismatches(a, b)
            %BITMISMATCHES Number of entries that differ (~=, as the C# helper), plus the size difference.
            a = double(a);
            b = double(b);
            if ~nuga.validations.CrossRepCommon.sameShape(a, b)
                r = 1.0 + max(numel(a), numel(b));
                return;
            end
            r = double(sum(a(:) ~= b(:)));
        end

        function d = minor(basis, rows)
            %MINOR det(basis(rows, :)); 1 for an empty row set (rows: 1-based indices).
            if isempty(rows)
                d = 1.0;
                return;
            end
            d = det(basis(rows, :));
        end

        function p = pluckerCoordinates(basis, weight)
            %PLUCKERCOORDINATES w*det(B(rows, :)) for every row set of the grade of B, in ascending mask order (C# ulong order).
            %   Returns a column vector; [weight] for a grade-0 basis.
            basis = double(basis);
            grade = size(basis, 2);
            if grade == 0
                p = double(weight);
                return;
            end
            rows = size(basis, 1);
            p = zeros(0, 1);
            for mask = 0:(2 ^ rows - 1)
                bits = bitget(mask, 1:rows);
                if sum(bits) ~= grade
                    continue;
                end
                p(end + 1, 1) = weight * nuga.validations.CrossRepCommon.minor(basis, find(bits)); %#ok<AGROW>
            end
        end

        function terms = pluckerTerms(basis, grade, weight, dimensions)
            %PLUCKERTERMS {index set: w*det(B(rows, :))} for every index set of the grade (C# PluckerTerms).
            %   Returns a struct array with fields Indices (1-based row) and Value, in ascending mask order.
            basis = double(basis);
            terms = struct('Indices', {}, 'Value', {});
            for mask = 0:(2 ^ dimensions - 1)
                bits = bitget(mask, 1:dimensions);
                if sum(bits) ~= grade
                    continue;
                end
                idx = find(bits);
                terms(end + 1) = struct('Indices', idx, ...
                    'Value', weight * nuga.validations.CrossRepCommon.minor(basis, idx)); %#ok<AGROW>
            end
        end

        function w = orientedWeight(referenceBasis, candidateBasis, candidateWeight)
            %ORIENTEDWEIGHT candidateWeight, negated when det(R' C) < 0 (unchanged for grade 0 or a grade mismatch).
            r = double(referenceBasis);
            c = double(candidateBasis);
            if size(r, 2) == 0 || size(r, 2) ~= size(c, 2)
                w = candidateWeight;
                return;
            end
            if det(r' * c) < 0.0
                w = -candidateWeight;
            else
                w = candidateWeight;
            end
        end

        function r = spanMismatch(basis, expected)
            %SPANMISMATCH norm((I - P_B)X)/norm(X) + norm((I - P_X)B)/norm(B), or 1 when the dimensions differ.
            b = double(basis);
            x = double(expected);
            if size(b, 2) ~= size(x, 2)
                r = 1.0;
                return;
            end
            if size(x, 2) == 0
                r = 0.0;
                return;
            end
            residual = @(bb, xx) norm(reshape(xx - bb * (nuga.kernels.Utils.pinv(bb) * xx), [], 1)) ...
                / max(norm(xx(:)), 5e-324);
            r = residual(b, x) + residual(x, b);
        end

        function b = basisMatrix(subspace)
            %BASISMATRIX The basis matrix of a subspace (subspace.getBasisMatrix()).
            b = double(subspace.getBasisMatrix());
        end

        function r = subspaceMismatch(actual, expected, c, orientation, unoriented)
            %SUBSPACEMISMATCH Blade equality in reference coordinates through Plucker coordinates (+2 when the dimensions differ).
            %   subspaceMismatch(actual, expected, c, orientation = 1, unoriented = false)
            if nargin < 4 || isempty(orientation), orientation = 1.0; end
            if nargin < 5 || isempty(unoriented), unoriented = false; end
            if actual.SubspaceDimensions ~= expected.SubspaceDimensions
                r = 2.0;
                return;
            end
            C = nuga.validations.CrossRepCommon;
            actualP = C.pluckerCoordinates(c.columnsToWitt(C.basisMatrix(actual)), double(actual.Weight)) ...
                * orientation;
            expectedP = C.pluckerCoordinates(C.basisMatrix(expected), double(expected.Weight));
            if unoriented
                r = min(norm(actualP - expectedP), norm(actualP + expectedP)) / max(1.0, norm(expectedP));
                return;
            end
            r = C.relativeDeviation(actualP, expectedP);
        end

        function r = rawSubspaceBitMismatches(actual, expected)
            %RAWSUBSPACEBITMISMATCHES Dimension and weight mismatches plus the basis bit mismatches.
            r = double(actual.SubspaceDimensions ~= expected.SubspaceDimensions) ...
                + double(double(actual.Weight) ~= double(expected.Weight)) ...
                + nuga.validations.CrossRepCommon.bitMismatches( ...
                    nuga.validations.CrossRepCommon.basisMatrix(actual), ...
                    nuga.validations.CrossRepCommon.basisMatrix(expected));
        end

        function err = eigenspaceMismatch(expected, actual, c)
            %EIGENSPACEMISMATCH Greedy pairing of eigenvalues within 1e-6*max(1, |lambda|); paired subspaces compared up to sign.
            %   expected, actual: eigenspace struct arrays (Eigenvalue, Subspace), in insertion order.
            err = 0.0;
            used = false(1, numel(actual));
            for e = 1:numel(expected)
                lam = expected(e).Eigenvalue;
                tolerance = 1e-6 * max(1.0, abs(lam));
                index = 0;
                for j = 1:numel(actual)
                    if ~used(j) && abs(actual(j).Eigenvalue - lam) <= tolerance
                        index = j;
                        break;
                    end
                end
                if index == 0
                    err = err + 1.0;
                    continue;
                end
                used(index) = true;
                err = err + nuga.validations.CrossRepCommon.subspaceMismatch( ...
                    actual(index).Subspace, expected(e).Subspace, c, 1.0, true);
            end
            err = err + sum(~used);
        end

        function tf = hasEigenvalueOnNegativeAxis(op, tolerance)
            %HASEIGENVALUEONNEGATIVEAXIS True when an eigenvalue is real (within tolerance*max(1, |lambda|)) and negative.
            if nargin < 2 || isempty(tolerance), tolerance = 1e-8; end
            tf = false;
            lams = eig(double(op));
            for k = 1:numel(lams)
                lam = lams(k);
                scale = max(1.0, abs(lam));
                if real(lam) < 0.0 && abs(imag(lam)) <= tolerance * scale
                    tf = true;
                    return;
                end
            end
        end

        function r = fitResidual(m, a, target)
            %FITRESIDUAL norm(M*A - target) (Frobenius for matrices).
            x = double(m) * double(a) - double(target);
            r = norm(x(:));
        end

        function u = euclideanOrthonormalBasis(frame)
            %EUCLIDEANORTHONORMALBASIS First k left singular vectors of the n x k frame (full SVD).
            frame = double(frame);
            [u, ~, ~] = svd(frame);
            u = u(:, 1:size(frame, 2));
        end

        function r = tryReference(compute)
            %TRYREFERENCE compute() as a double array, or [] (Python None) when it throws (out-of-memory is rethrown).
            try
                r = double(compute());
            catch ME
                if strcmp(ME.identifier, 'MATLAB:nomem')
                    rethrow(ME);
                end
                r = [];
            end
        end
    end

    % =========================================================== compensated kernels
    methods (Static)
        function [s, lo] = accumulateTwoSum(hi, lo, term, termError)
            %ACCUMULATETWOSUM Add term + termError to the double-double (hi, lo) (Knuth TwoSum).
            s = hi + term;
            z = s - hi;
            lo = lo + ((hi - (s - z)) + (term - z) + termError);
        end

        function [value, lo] = compensatedBilinear(metric, u, v)
            %COMPENSATEDBILINEAR u'*M*v in double-double: [Hi, Lo] with Hi = fl(Hi + Lo).
            m = double(metric);
            u = double(u(:));
            v = double(v(:));
            n = size(u, 1);
            hi = 0.0;
            lo = 0.0;
            for i = 1:n
                ui = u(i);
                if ui == 0.0
                    continue;
                end
                for j = 1:n
                    mij = m(i, j);
                    if mij == 0.0
                        continue;
                    end
                    vj = v(j);
                    p = mij * vj;
                    pError = nuga.validations.CrossRepCommon.twoProdError(mij, vj, p);
                    t = ui * p;
                    tError = nuga.validations.CrossRepCommon.twoProdError(ui, p, t) + ui * pError;
                    [hi, lo] = nuga.validations.CrossRepCommon.accumulateTwoSum(hi, lo, t, tError);
                end
            end
            value = hi + lo;
            lo = lo - (value - hi);
        end

        function g = compensatedGram(metric, basis)
            %COMPENSATEDGRAM B'*M*B with every entry a compensated bilinear form (symmetric).
            b = double(basis);
            k = size(b, 2);
            g = zeros(k, k);
            for j = 1:k
                for i = 1:j
                    value = nuga.validations.CrossRepCommon.compensatedBilinear(metric, b(:, i), b(:, j));
                    g(i, j) = value;
                    g(j, i) = value;
                end
            end
        end

        function out = compensatedProduct(metric, columns)
            %COMPENSATEDPRODUCT M*X with every entry a compensated dot product.
            m = double(metric);
            x = double(columns);
            n = size(m, 1);
            k = size(x, 2);
            out = zeros(n, k);
            for col = 1:k
                for i = 1:n
                    hi = 0.0;
                    lo = 0.0;
                    for j = 1:n
                        mij = m(i, j);
                        if mij == 0.0
                            continue;
                        end
                        xj = x(j, col);
                        p = mij * xj;
                        [hi, lo] = nuga.validations.CrossRepCommon.accumulateTwoSum(hi, lo, p, ...
                            nuga.validations.CrossRepCommon.twoProdError(mij, xj, p));
                    end
                    out(i, col) = hi + lo;
                end
            end
        end

        function s = doubleDoubleSum(varargin)
            %DOUBLEDOUBLESUM Sum of double-double terms: doubleDoubleSum([hi1 lo1], [hi2 lo2], ...).
            %   Each argument is a [hi, lo] pair (or an m x 2 matrix of pairs, taken row by row).
            hi = 0.0;
            lo = 0.0;
            for a = 1:numel(varargin)
                t = double(varargin{a});
                t = reshape(t, [], 2);
                for r = 1:size(t, 1)
                    [hi, lo] = nuga.validations.CrossRepCommon.accumulateTwoSum(hi, lo, t(r, 1), t(r, 2));
                end
            end
            s = hi + lo;
        end
    end

    methods (Static, Hidden)
        function r = fma(a, b, c)
            %FMA math.fma (Python _fma): nuga.kernels.Utils.fma.
            r = nuga.kernels.Utils.fma(a, b, c);
        end

        function e = twoProdError(a, b, p)
            %TWOPRODERROR The exact error a*b - p of a rounded product p = fl(a*b) (fma(a, b, -p)).
            e = nuga.kernels.Utils.fma(a, b, -p);
        end
    end

    % =========================================================== random inputs, reference maps
    methods (Static)
        function c = randomSkew(random, n, frobeniusNorm)
            %RANDOMSKEW Random n x n skew matrix (entries uniform in [-1, 1), column by column) scaled to the given Frobenius norm.
            c = zeros(n, n);
            for j = 2:n
                for i = 1:(j - 1)
                    x = 2.0 * random.nextDouble() - 1.0;
                    c(i, j) = x;
                    c(j, i) = -x;
                end
            end
            nrm = norm(c, 'fro');
            if nrm > 0.0
                c = c * (frobeniusNorm / nrm);
            end
        end

        function a = randomDense(random, rows, columns)
            %RANDOMDENSE rows x columns matrix with entries uniform in [-1, 1), drawn column by column.
            a = zeros(rows, columns);
            for j = 1:columns
                for i = 1:rows
                    a(i, j) = 2.0 * random.nextDouble() - 1.0;
                end
            end
        end

        function values = randomWideRangeArray(random, n)
            %RANDOMWIDERANGEARRAY n random signed values with magnitudes spread over 1e-8 .. 1e8.
            values = zeros(n, 1);
            for i = 1:n
                if random.next(2) == 0
                    sgn = -1.0;
                else
                    sgn = 1.0;
                end
                values(i) = sgn * (0.5 + random.nextDouble()) * 10.0 ^ (16.0 * random.nextDouble() - 8.0);
            end
        end

        function result = referenceExp(a)
            %REFERENCEEXP exp(A) by scaling and squaring a Taylor series (C# ReferenceExp).
            a = double(a);
            n = size(a, 1);
            if n
                nrm = max(sum(abs(a), 1));      % L1 norm (max column sum)
            else
                nrm = 0.0;
            end
            if nrm > 0.5
                squarings = ceil(log2(nrm / 0.5));
            else
                squarings = 0;
            end
            scaled = a / 2.0 ^ squarings;
            result = eye(n);
            term = eye(n);
            for k = 1:40
                term = term * scaled / k;
                result = result + term;
                if norm(term, 'fro') <= 1e-18 * norm(result, 'fro')
                    break;
                end
            end
            for s = 1:squarings
                result = result * result;
            end
        end

        function r = safeCall(fn, varargin)
            %SAFECALL fn(args...), or the default ([] = None) when it throws: safeCall(fn, args..., 'Default', d).
            default = [];
            if numel(varargin) >= 2 && (ischar(varargin{end - 1}) || isstring(varargin{end - 1})) ...
                    && strcmpi(varargin{end - 1}, 'Default')
                default = varargin{end};
                varargin = varargin(1:end - 2);
            end
            try
                r = nuga.validations.CrossRepCommon.callForValue(@() fn(varargin{:}));
            catch
                r = default;
            end
        end

        function c = combinations(n, k)
            %COMBINATIONS itertools.combinations(range(n), k) as the rows of a matrix of 1-based indices.
            %   Lexicographic order; a 1 x 0 row for k = 0 and a 0 x k matrix when k > n.
            if k == 0
                c = zeros(1, 0);
            elseif k > n
                c = zeros(0, k);
            elseif n == 1
                c = 1;
            else
                c = nchoosek(1:n, k);
            end
        end
    end

    % =========================================================== guarded, named checks
    methods (Static)
        function [threw, value] = attempt(fn)
            %ATTEMPT Run fn and report whether it threw (C# Attempt): [threw, value], value = [] when it threw.
            try
                value = nuga.validations.CrossRepCommon.callForValue(fn);
                threw = false;
            catch
                threw = true;
                value = [];
            end
        end

        function tf = threw(fn)
            %THREW True when fn throws.
            tf = nuga.validations.CrossRepCommon.attempt(fn);
        end

        function r = mismatch(same)
            %MISMATCH 0 when same is true, 1 otherwise.
            if same
                r = 0.0;
            else
                r = 1.0;
            end
        end

        function s = signCode(value)
            %SIGNCODE -1, 0 or 1: 0 if v == 0, 1 if v > 0, -1 otherwise (so NaN gives -1, as in Python).
            v = double(value);
            if v == 0.0
                s = 0;
            elseif v > 0.0
                s = 1;
            else
                s = -1;
            end
        end

        function printFlaggedChecks(out, worst, tolerance)
            %PRINTFLAGGEDCHECKS For each representation, the checks whose worst value exceeds the display tolerance (at most 8).
            %   worst: struct (field = representation name, in field order) or containers.Map (sorted
            %   names), each value a containers.Map check -> worst value. Flagged checks are listed by
            %   decreasing value, ties by decreasing check name (Python sorts (value, name) pairs in
            %   reverse); NaN sorts first.
            [names, tables] = nuga.validations.CrossRepCommon.namedTables(worst);
            for t = 1:numel(names)
                checks = tables{t};
                keys = checks.keys();
                values = cell2mat(checks.values());
                if isempty(keys)
                    continue;
                end
                keep = values > tolerance | isnan(values);
                keys = keys(keep);
                values = values(keep);
                if isempty(keys)
                    continue;
                end
                % reverse lexicographic order of (value, key): NaN first, then decreasing value,
                % ties by decreasing key (containers.Map keys are already in ascending order)
                order = numel(keys):-1:1;
                keys = keys(order);
                values = values(order);
                v = values;
                v(isnan(v)) = Inf;
                [~, idx] = sort(v, 'descend');          % stable: keeps the decreasing-key order of ties
                nanFirst = [idx(isnan(values(idx))), idx(~isnan(values(idx)))];
                nanFirst = nanFirst(1:min(8, numel(nanFirst)));
                out(sprintf('  %s checks above display tolerance (worst over all trials):', names{t}));
                for k = nanFirst
                    out(sprintf('    %s  %s', nuga.validations.CrossRepCommon.formatE(values(k), 12, 5), keys{k}));
                end
                out('');
            end
        end

        function w = worstTable()
            %WORSTTABLE A new empty "worst value per check" table (Python {}): containers.Map char -> double.
            w = containers.Map('KeyType', 'char', 'ValueType', 'double');
        end
    end

    methods (Static, Hidden)
        function r = equalValues(expected, actual)
            %EQUALVALUES 0 when the two decision values are equal (same shape and entries), 1 otherwise.
            if isequal(expected, actual)
                r = 0.0;
            else
                r = 1.0;
            end
        end

        function tf = sameShape(a, b)
            %SAMESHAPE Same size, a row and a column of the same length counting as one 1-D shape.
            tf = isequal(size(a), size(b)) || (isvector(a) && isvector(b) && numel(a) == numel(b) ...
                && ~isscalar(a));
        end

        function value = callForValue(fn)
            %CALLFORVALUE value = fn(); [] when fn returns nothing (a call of a void method).
            try
                value = fn();
            catch ME
                if any(strcmp(ME.identifier, {'MATLAB:maxlhs', 'MATLAB:TooManyOutputs', ...
                        'MATLAB:unassignedOutputs'}))
                    fn();
                    value = [];
                else
                    rethrow(ME);
                end
            end
        end

        function [names, tables] = namedTables(worst)
            %NAMEDTABLES Names and tables of a struct or containers.Map of per-representation tables.
            if isstruct(worst)
                names = fieldnames(worst)';
                tables = cellfun(@(f) worst.(f), names, 'UniformOutput', false);
            else
                names = worst.keys();
                tables = worst.values();
            end
        end

        function s = formatE(x, width, precision)
            %FORMATE Python's f"{x:<width>.<precision>E}" (NAN, INF and -INF spelled as Python does).
            if isnan(x)
                s = sprintf('%*s', width, 'NAN');
            elseif isinf(x)
                if x > 0
                    s = sprintf('%*s', width, 'INF');
                else
                    s = sprintf('%*s', width, '-INF');
                end
            else
                s = sprintf('%*.*E', width, precision, x);
            end
        end

        function name = exceptionTypeName(ME)
            %EXCEPTIONTYPENAME Python type(exc).__name__ for a MATLAB error: 'nuga:ValueError' -> 'ValueError'.
            %   Errors that do not come from the nuga error convention keep their full identifier
            %   ('MException' when they have none).
            id = ME.identifier;
            if startsWith(id, 'nuga:')
                name = id(6:end);
            elseif isempty(id)
                name = 'MException';
            else
                name = id;
            end
        end
    end
end
