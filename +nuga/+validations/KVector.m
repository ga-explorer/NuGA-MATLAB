classdef KVector
    %KVECTOR A k-vector by its coefficients on the coordinate k-blades, in ascending mask order (port of subspaces_oracle.KVector).
    %   The double-double k-vector algebra of the subspace oracle: blades are compared and
    %   combined through their Plucker coordinates. Coefficients is a sym column of vpa
    %   numbers (Python: a list of mpf) in the order of OracleKernels.subsets(Dimensions,
    %   Grade). A value class: scale, add and contract return new k-vectors. Needs the
    %   Symbolic Math Toolbox, as every oracle class (see nuga.validations.DD).
    %
    %   x = nuga.validations.KVector(dimensions, grade, coefficients)
    %   x = nuga.validations.KVector.of(basis, weight)     % weight * (columns of the DDMatrix basis)
    %
    %   Porting notes. Python's layout returns (masks, {mask: position}); here
    %   [masks, index] = layout(n, k) with index(mask + 1) the 1-based position of mask (0 for
    %   a mask of another grade). Every symbolic call costs about a millisecond, so:
    %   * of computes the Plucker coordinates of grades 0, 1, 2 and n with whole-column
    %     operations (2 x 2 minors as a11*a22 - a21*a12) and the other grades minor by minor,
    %     as OracleKernels.pluckerCoordinates; the values agree to rounding (1e-34). Each minor
    %     follows Python's determinant (mpmath's det): 0 when mpmath's pivoted LU finds a
    %     pivot or row sum <= ||minor||_1 * 2^-105 (a unit column next to a 1e56 column), which
    %     DDMatrix.determinant does not reproduce;
    %   * contract builds the contraction as one sparse product (the pattern of each
    %     (n, grade) is cached) instead of Python's loop over the masks;
    %   * the constructor takes the coefficients as given (a sym column of C(n, k) entries)
    %     and Count is their number, so that no size query reaches the symbolic engine.

    properties (SetAccess = protected)
        Dimensions      % n
        Grade           % k
        Coefficients    % sym column of the coefficients (C(n, k) entries)
        Count           % number of coefficients, C(n, k) (0 for k > n)
    end

    properties (Dependent)
        Norm            % sqrt(sum of float(c)^2) as a double
    end

    methods
        function obj = KVector(dimensions, grade, coefficients)
            %KVECTOR KVector(dimensions, grade, coefficients) with coefficients a sym column of C(n, k) entries.
            obj.Dimensions = double(dimensions);
            obj.Grade = double(grade);
            obj.Count = numel(nuga.validations.SubspacesAccuracyEvaluator.layout(obj.Dimensions, obj.Grade));
            if obj.Count == 0
                obj.Coefficients = sym(zeros(0, 1));
            else
                obj.Coefficients = coefficients;
            end
        end

        function x = get.Norm(obj)
            if obj.Count == 0
                x = 0.0;
                return;
            end
            d = double(obj.Coefficients);
            s = 0.0;
            for i = 1:numel(d)
                s = s + d(i) * d(i);
            end
            x = sqrt(s);
        end

        function r = scale(obj, factor)
            %SCALE Every coefficient times factor (a DD value or a double, converted exactly).
            if obj.Count == 0
                r = obj;
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            f = nuga.validations.SubspacesAccuracyEvaluator.ddOf(factor);
            r = nuga.validations.KVector(obj.Dimensions, obj.Grade, feval(symengine, '_mult', obj.Coefficients, f));
        end

        function r = add(obj, other, sign)
            %ADD The sum (sign > 0, default) or the difference (sign <= 0) of two k-vectors of the same grade.
            %   As Python's zip, the coefficients are paired up to the shorter list.
            if nargin < 3
                sign = 1;
            end
            count = min(obj.Count, other.Count);
            if count == 0
                r = nuga.validations.KVector(obj.Dimensions, obj.Grade, sym(zeros(0, 1)));
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            a = obj.Coefficients;
            b = other.Coefficients;
            if obj.Count ~= other.Count
                a = a(1:count);
                b = b(1:count);
            end
            if sign > 0
                c = feval(symengine, '_plus', a, b);
            else
                c = feval(symengine, '_subtract', a, b);
            end
            r = nuga.validations.KVector(obj.Dimensions, obj.Grade, c);
        end

        function r = contract(obj, covector)
            %CONTRACT a⌋X given the covector M*a (an n x 1 DDMatrix); the zero scalar for a scalar X.
            n = obj.Dimensions;
            if obj.Grade == 0
                r = nuga.validations.KVector.zero(n, 0);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            pattern = nuga.validations.KVector.contractionPattern(n, obj.Grade);
            values = covector.A(pattern.Covector) .* pattern.Sign;
            t = sym(zeros(pattern.Size));
            t(pattern.Linear) = values;
            c = feval(symengine, '_mult', t, obj.Coefficients);
            if pattern.Size(1) == 1
                c = c(1);       % a scalar: a 1 x 1 product is a MuPAD matrix
            end
            r = nuga.validations.KVector(n, obj.Grade - 1, c);
        end
    end

    methods (Static)
        function [masks, index] = layout(n, k)
            %LAYOUT Masks of the k-subsets of {1..n} (increasing) and index(mask + 1) = 1-based position.
            [masks, index] = nuga.validations.SubspacesAccuracyEvaluator.layout(n, k);
        end

        function v = of(basis, weight)
            %OF The k-vector weight * (columns of the DDMatrix basis), by its Plucker coordinates.
            v = nuga.validations.KVector(basis.Rows, basis.Columns, nuga.validations.KVector.pluckerOf(basis, ...
                nuga.validations.SubspacesAccuracyEvaluator.ddOf(weight)));
        end

        function v = zero(n, k)
            %ZERO The zero k-vector of an n-dimensional space.
            masks = nuga.validations.SubspacesAccuracyEvaluator.layout(n, k);
            v = nuga.validations.KVector(n, k, sym(zeros(numel(masks), 1)));
        end

        function v = scalar(n, value)
            %SCALAR The grade-0 k-vector of value (a DD value or a double).
            v = nuga.validations.KVector(n, 0, nuga.validations.SubspacesAccuracyEvaluator.ddOf(value));
        end
    end

    methods (Static, Hidden)
        function p = pluckerOf(basis, weight)
            %PLUCKEROF weight * det(basis(rows, :)) for every row subset in mask order (OracleKernels.pluckerCoordinates).
            %   Each minor follows mpmath's det: it is 0 when mpmath's pivoted LU declares the
            %   minor numerically singular (numericallySingular, decided on the rounded minor).
            n = basis.Rows;
            k = basis.Columns;
            if k > n
                p = sym(zeros(0, 1));
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            a = basis.A;
            if k == 0
                p = weight;
                return;
            end
            if k == 1    % a 1 x 1 minor is never declared singular (mpmath checks no pivot for n = 1)
                p = feval(symengine, '_mult', a, weight);
                return;
            end
            ad = double(a);
            if k == n
                if nuga.validations.KVector.numericallySingular(ad)
                    p = nuga.validations.DD.ZERO;
                else
                    p = feval(symengine, '_mult', feval(symengine, 'det', a), weight);
                end
                return;
            end
            masks = nuga.validations.SubspacesAccuracyEvaluator.layout(n, k);
            count = numel(masks);
            singular = false(count, 1);
            rows = cell(count, 1);
            for i = 1:count
                rows{i} = nuga.validations.OracleKernels.maskIndices(masks(i));
                singular(i) = nuga.validations.KVector.numericallySingular(ad(rows{i}, :));
            end
            if k == 2
                pairs = nuga.validations.KVector.pairRows(n);
                c1 = a(:, 1);
                c2 = a(:, 2);
                minors = c1(pairs(:, 1)) .* c2(pairs(:, 2)) - c1(pairs(:, 2)) .* c2(pairs(:, 1));
            else
                minors = sym(zeros(count, 1));
                for i = 1:count
                    if ~singular(i)
                        minors(i) = feval(symengine, 'det', a(rows{i}, :));
                    end
                end
            end
            if any(singular)
                minors(singular) = nuga.validations.DD.ZERO;
            end
            p = feval(symengine, '_mult', minors, weight);
        end

        function tf = numericallySingular(m)
            %NUMERICALLYSINGULAR True when mpmath's LU_decomp of the square double matrix m raises 'numerically singular'.
            %   Port of the checks of mpmath's LU_decomp (row sums and pivots <= ||m||_1 * eps,
            %   eps = 2^-105 at 106 bits; the pivot row maximises |m(k, j)| / row sum), for which
            %   mpmath's det returns 0. The decision is made on the minor rounded to doubles.
            n = size(m, 1);
            tf = true;
            tol = max(sum(abs(m), 1)) * 2 ^ -105;
            for j = 1:n - 1
                biggest = 0;
                pivot = 0;
                for k = j:n
                    s = sum(abs(m(k, j:n)));
                    if s <= tol
                        return;
                    end
                    current = abs(m(k, j)) / s;
                    if current > biggest
                        biggest = current;
                        pivot = k;
                    end
                end
                if pivot == 0
                    return;
                end
                m([j, pivot], :) = m([pivot, j], :);
                if abs(m(j, j)) <= tol
                    return;
                end
                for i = j + 1:n
                    m(i, j) = m(i, j) / m(j, j);
                    m(i, j + 1:n) = m(i, j + 1:n) - m(i, j) * m(j, j + 1:n);
                end
            end
            tf = n > 1 && abs(m(n, n)) <= tol;
        end

        function pairs = pairRows(n)
            %PAIRROWS The 1-based row pairs (i < j) of the 2-subsets in mask order (cached).
            persistent cache
            if isempty(cache)
                cache = containers.Map('KeyType', 'double', 'ValueType', 'any');
            end
            if isKey(cache, n)
                pairs = cache(n);
                return;
            end
            masks = nuga.validations.SubspacesAccuracyEvaluator.layout(n, 2);
            pairs = zeros(numel(masks), 2);
            for i = 1:numel(masks)
                pairs(i, :) = nuga.validations.OracleKernels.maskIndices(masks(i));
            end
            cache(n) = pairs;
        end

        function pattern = contractionPattern(n, grade)
            %CONTRACTIONPATTERN Struct of the sparse contraction map from grade to grade - 1 (cached).
            %   Entry (r, c) of the C(n, grade - 1) x C(n, grade) map is Sign * covector(Covector)
            %   for target mask r and source mask c = r | bit i (i not in r), Sign = (-1)^(number of
            %   bits of r below i), as Python's contract.
            persistent cache
            if isempty(cache)
                cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
            end
            key = sprintf('%d,%d', n, grade);
            if isKey(cache, key)
                pattern = cache(key);
                return;
            end
            targets = nuga.validations.SubspacesAccuracyEvaluator.layout(n, grade - 1);
            [sources, sourceIndex] = nuga.validations.SubspacesAccuracyEvaluator.layout(n, grade);
            rows = zeros(0, 1);
            cols = zeros(0, 1);
            covectorIndex = zeros(0, 1);
            signs = zeros(0, 1);
            for r = 1:numel(targets)
                mask = targets(r);
                for i = 0:n - 1
                    bit = 2 ^ i;
                    if bitand(mask, bit)
                        continue;
                    end
                    position = sum(bitget(bitand(mask, bit - 1), 1:max(i, 1)));
                    rows(end + 1, 1) = r; %#ok<AGROW>
                    cols(end + 1, 1) = sourceIndex(bitor(mask, bit) + 1); %#ok<AGROW>
                    covectorIndex(end + 1, 1) = i + 1; %#ok<AGROW>
                    if mod(position, 2) == 0
                        signs(end + 1, 1) = 1; %#ok<AGROW>
                    else
                        signs(end + 1, 1) = -1; %#ok<AGROW>
                    end
                end
            end
            sz = [numel(targets), numel(sources)];
            pattern = struct('Size', sz, 'Rows', rows, 'Cols', cols, 'Covector', covectorIndex, 'Sign', signs, ...
                'Linear', sub2ind(sz, rows, cols));
            cache(key) = pattern;
        end
    end
end
