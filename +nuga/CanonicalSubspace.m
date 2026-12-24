classdef CanonicalSubspace < nuga.QuadraticSubspace
    %CANONICALSUBSPACE A blade of a nuga.CanonicalQuadraticSpace (diagonal metric).
    %   Port of nuga.subspaces.canonical.CanonicalSubspace. The metric algorithms are those
    %   of nuga.QuadraticSubspace; this class adds the factories and the conformal (CGA)
    %   helpers that read a Minkowski e+ / e- pair (the last two basis vectors) as e_o / e_inf.
    %
    %   s = nuga.CanonicalSubspace(space, basisVectors, weight, assumeOrthonormal)
    %
    %   Porting notes
    %   - _format_number is the Hidden method formatNumberInternal (the name formatNumber
    %     is taken by a static helper of nuga.GrassmannSubspace).
    %   - The (index tuple, coefficient) terms of _eoi_terms are a struct array with
    %     fields Indices (1-based row) and Value.

    methods
        function obj = CanonicalSubspace(varargin)
            %CANONICALSUBSPACE Blade spanned by the columns of basisVectors, times weight.
            obj@nuga.QuadraticSubspace(varargin{:});
        end

        % C# GetMetricCross{Matrix,Vector}Optimized: the diagonal kernels already are the optimized path

        function c = getMetricCrossMatrixOptimized(obj, otherMatrix)
            %GETMETRICCROSSMATRIXOPTIMIZED Same as getMetricCrossMatrix.
            c = obj.getMetricCrossMatrix(otherMatrix);
        end

        function x = getMetricCrossVectorOptimized(obj, vector)
            %GETMETRICCROSSVECTOROPTIMIZED Same as getMetricCrossVector.
            x = obj.getMetricCrossVector(vector);
        end

        % ------------------------------------------------------------ CGA helpers

        function v = getCgaVectorEoScalar(obj)
            %GETCGAVECTOREOSCALAR e_o coefficient w (q_n - q_{n-1}) of a conformal vector (0 for a Euclidean metric).
            if ~obj.isVector()
                error('nuga:RuntimeError', 'Subspace is not a vector.');
            end
            if obj.Space.IsEuclidean
                v = 0.0;
                return;
            end
            [ep, en] = obj.cgaIndices();
            if obj.Space.IsMinkowski
                v = obj.Weight * (obj.BasisMatrix(en, 1) - obj.BasisMatrix(ep, 1));
                return;
            end
            error('nuga:RuntimeError', 'The space is not a Minkowski (conformal) space.');
        end

        function v = getCgaVectorEiScalar(obj)
            %GETCGAVECTOREISCALAR e_inf coefficient w (q_n + q_{n-1}) / 2 of a conformal vector (0 for a Euclidean metric).
            if ~obj.isVector()
                error('nuga:RuntimeError', 'Subspace is not a vector.');
            end
            if obj.Space.IsEuclidean
                v = 0.0;
                return;
            end
            [ep, en] = obj.cgaIndices();
            if obj.Space.IsMinkowski
                v = obj.Weight * (obj.BasisMatrix(en, 1) + obj.BasisMatrix(ep, 1)) / 2;
                return;
            end
            error('nuga:RuntimeError', 'The space is not a Minkowski (conformal) space.');
        end

        function s = toCgaEpnText(obj)
            %TOCGAEPNTEXT GA text with the last two basis vectors named p and n.
            s = obj.toGaText(obj.epnSubscripts());
        end

        function s = toCgaEpnLatex(obj)
            %TOCGAEPNLATEX GA LaTeX with the last two basis vectors named p and n.
            s = obj.toGaLatex(obj.epnSubscripts());
        end

        function s = toCgaEoiText(obj)
            %TOCGAEOITEXT Text of the blade in the conformal basis (e_o = o, e_inf = the infinity sign).
            s = obj.eoiString(false);
        end

        function s = toCgaEoiLatex(obj)
            %TOCGAEOILATEX LaTeX of the blade in the conformal basis (e_o, e_infty).
            s = obj.eoiString(true);
        end
    end

    methods (Hidden)
        function [ep, en] = cgaIndices(obj)
            %CGAINDICES 1-based rows of e+ and e- (the last two).
            n = obj.SpaceDimensions;
            ep = n - 1;
            en = n;
        end

        function subs = epnSubscripts(obj)
            %EPNSUBSCRIPTS Basis subscripts '1', ..., 'n-2', 'p', 'n' (cell row).
            n = obj.SpaceDimensions;
            subs = arrayfun(@(i) sprintf('%d', i), 1:n, 'UniformOutput', false);
            subs{n - 1} = 'p';
            subs{n} = 'n';
        end

        function terms = eoiTerms(obj)
            %EOITERMS Outer-product coordinates in the basis (e_1, ..., e_o, e_inf), sorted by (grade, indices).
            %   Struct array with fields Indices (1-based row; n-1 is e_o, n is e_inf) and Value.
            if ~obj.Space.IsMinkowski
                error('nuga:RuntimeError', 'The space is not a Minkowski (conformal) space.');
            end
            n = obj.SpaceDimensions;
            plus = n - 1;
            minus = n;
            z = obj.Tolerances.Zero;
            keys = cell(1, 0);
            vals = zeros(1, 0);

            function add(key, value)
                %ADD Add value to the term with the index set key; the first use creates the term.
                key = sort(key);
                pos = nuga.BladeFactoryMixin.findKey(keys, key);
                if pos == 0
                    v = 0.0 + value;
                else
                    v = vals(pos) + value;
                end
                if abs(v) <= z
                    if pos ~= 0
                        keys(pos) = [];
                        vals(pos) = [];
                    end
                elseif pos == 0
                    keys{end + 1} = key;
                    vals(end + 1) = v;
                else
                    vals(pos) = v;
                end
            end

            dict = obj.getGaBasisScalarDictionary();
            for t = 1:numel(dict)
                key = reshape(dict(t).Indices, 1, []);
                coeff = dict(t).Value;
                hasPlus = any(key == plus);
                hasMinus = any(key == minus);
                euclid = key(key ~= plus & key ~= minus);
                if ~hasPlus && ~hasMinus
                    add(euclid, coeff);
                elseif hasPlus && ~hasMinus
                    add([euclid, plus], -coeff);
                    add([euclid, minus], 0.5 * coeff);
                elseif ~hasPlus && hasMinus
                    add([euclid, plus], coeff);
                    add([euclid, minus], 0.5 * coeff);
                else
                    add([euclid, plus, minus], -coeff);
                end
            end
            keep = abs(vals) > z;
            keys = keys(keep);
            vals = vals(keep);
            terms = struct('Indices', {}, 'Value', {});
            if isempty(keys)
                return;
            end
            lens = cellfun(@numel, keys);
            sortKey = zeros(numel(keys), 1 + max(lens));
            for i = 1:numel(keys)
                sortKey(i, 1) = lens(i);
                sortKey(i, 2:1 + lens(i)) = keys{i};
            end
            [~, order] = sortrows(sortKey);
            for i = 1:numel(order)
                terms(i).Indices = keys{order(i)};
                terms(i).Value = vals(order(i));
            end
        end

        function s = formatNumberInternal(obj, value, latex)
            %FORMATNUMBERINTERNAL Coefficient text of the e_o/e_inf forms (Python _format_number).
            if isnan(value)
                s = '\text{NaN}';
                return;
            end
            if isinf(value)
                s = '\infty';
                return;
            end
            eqTol = obj.Tolerances.Equivalence;
            if abs(value - round(value)) <= eqTol
                s = sprintf('%.0f', round(value) + 0);
                return;
            end
            if latex
                fracs = [1 2; 1 4; 3 4; 1 3; 2 3; 1 6; 5 6];
                for i = 1:size(fracs, 1)
                    num = fracs(i, 1);
                    den = fracs(i, 2);
                    if abs(value - num / den) <= eqTol
                        s = sprintf('\\frac{%d}{%d}', num, den);
                        return;
                    end
                end
                for den = 2:20
                    num = round(value * den);
                    if abs(value - num / den) <= eqTol && abs(num) > obj.Tolerances.Zero
                        if abs(num - 1.0) <= eqTol
                            s = sprintf('\\frac{1}{%d}', den);
                        else
                            s = sprintf('\\frac{%s}{%d}', nuga.CanonicalSubspace.pythonFloatRepr(num), den);
                        end
                        return;
                    end
                end
            end
            s = sprintf('%.6G', value);
        end

        function s = eoiString(obj, latex)
            %EOISTRING Text (latex = false) or LaTeX of the e_o/e_inf terms.
            terms = obj.eoiTerms();
            if isempty(terms)
                s = '0';
                return;
            end
            n = obj.SpaceDimensions;
            eqTol = obj.Tolerances.Equivalence;
            s = '';
            for t = 1:numel(terms)
                key = terms(t).Indices;
                c = terms(t).Value;
                a = abs(c);
                if t == 1
                    if c < 0
                        prefix = '-';
                    else
                        prefix = '';
                    end
                elseif c < 0
                    prefix = ' - ';
                else
                    prefix = ' + ';
                end
                if isempty(key)
                    s = [s, prefix, obj.formatNumberInternal(a, latex)]; %#ok<AGROW>
                    continue;
                end
                if abs(a - 1.0) < eqTol
                    coeff = '';
                else
                    coeff = [obj.formatNumberInternal(a, latex), ' '];
                end
                names = cell(1, numel(key));
                for j = 1:numel(key)
                    idx = key(j);
                    if idx == n - 1
                        names{j} = 'o';
                    elseif idx == n
                        if latex
                            names{j} = '\infty';
                        else
                            names{j} = char(8734);
                        end
                    else
                        names{j} = sprintf('%d', idx);
                    end
                end
                if latex
                    blade = ['\boldsymbol{e}_{', strjoin(names, ','), '}'];
                else
                    blade = ['<', strjoin(names, ','), '>'];
                end
                s = [s, prefix, coeff, blade]; %#ok<AGROW>
            end
            if isempty(s)
                s = '0';
            end
        end
    end

    methods (Static)
        function s = fromColumnVectors(space, basis, weight, assumeOrthonormal)
            %FROMCOLUMNVECTORS Blade spanned by the columns of basis.
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            s = nuga.CanonicalSubspace(space, basis, weight, assumeOrthonormal);
        end

        function s = fromVectors(space, vectors, weight, assumeOrthonormal)
            %FROMVECTORS Blade spanned by the vectors (columns of a matrix or a cell array of vectors).
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            if isempty(vectors)
                % numpy.column_stack of an empty list
                error('nuga:ValueError', 'need at least one array to concatenate');
            end
            m = nuga.GrassmannSubspace.stackVectors(vectors, space.Dimensions);
            s = nuga.CanonicalSubspace(space, m, weight, assumeOrthonormal);
        end

        function s = fromPoints(space, points, subspaceDimension, weight)
            %FROMPOINTS Best-fit subspace (through the origin) of dimension at most subspaceDimension.
            if nargin < 4 || isempty(weight)
                weight = 1.0;
            end
            g = nuga.GrassmannSubspace.fromPoints(space, points, subspaceDimension, weight);
            s = nuga.CanonicalSubspace(space, g.BasisMatrix, g.Weight, true);
        end
    end

    methods (Static, Hidden)
        function s = pythonFloatRepr(x)
            %PYTHONFLOATREPR Python repr of an integer-valued float (e.g. '7.0', '1e+17').
            if abs(x) < 1e16
                s = sprintf('%.1f', x);
                return;
            end
            for p = 1:17
                s = sprintf('%.*e', p - 1, x);
                if str2double(s) == x
                    break;
                end
            end
            [mant, ex] = strtok(s, 'e');
            if contains(mant, '.')
                mant = regexprep(mant, '\.?0+$', '');
            end
            e = str2double(ex(2:end));
            s = sprintf('%se%+03d', mant, e);
        end
    end
end
