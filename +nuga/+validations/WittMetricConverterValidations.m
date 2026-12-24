classdef WittMetricConverterValidations
    %WITTMETRICCONVERTERVALIDATIONS Round-trip accuracy of nuga.converters.WittMetricConverter.
    %   Port of validations/witt_metric_converter_validations.py (C# WittMetricConverterValidations.cs):
    %   round trips of vectors, column matrices, subspaces, bivectors, similitudes and bivector
    %   exponentials, plus similarity-matrix factorisation.
    %
    %   As in C#, validateAll runs only the bivector-exponential check (the others are
    %   commented out there); validateAll(maxDim, 'all') runs every check. Each check returns
    %   its statistics (nuga.validations.DataStatistics, two outputs for the Witt -> metric ->
    %   Witt and metric -> Witt -> metric round trips) so tests can assert on them.
    %
    %   r = nuga.validations.WittMetricConverterValidations.validateAll(12, 'all', @(s) []);
    %   [wmw, mwm] = nuga.validations.WittMetricConverterValidations.validateVectors(converter);
    %
    %   Python's _Rand (a CsRandom with GetFloat64 / GetInt32) is the internal helper
    %   randomSource(converter) (a CsRandom seeded with n + 42) with the Static Hidden functions
    %   getFloat64(rnd, lo, hi) and getInt32(rnd, lo, hi). rand.GetMathNetRealVector(n, w)
    %   (GAFL extension) is reproduced as a uniform [-1, 1] vector scaled by w.

    properties (Constant)
        TRIALS = 100
    end

    % ================================================================== formatting
    methods (Static)
        function s = headerString(label)
            %HEADERSTRING The table header: label | Min | Median | Max | Outliers.
            s = sprintf('%-40s | %12s | %12s | %12s | %12s', label, 'Min', 'Median', 'Max', 'Outliers');
        end

        function s = statsString(stats, label)
            %STATSSTRING One table row: label | min | median | max | outlier ratio (12.5E).
            f = @nuga.validations.CrossRepCommon.formatE;
            s = sprintf('%-40s | %s | %s | %s | %s', label, f(stats.getMin(), 12, 5), ...
                f(stats.getMedian(), 12, 5), f(stats.getMax(), 12, 5), ...
                f(stats.getModifiedZScoreOutlierRatio(), 12, 5));
        end
    end

    % ================================================================== random source (_Rand)
    methods (Static, Hidden)
        function r = randomSource(converter)
            %RANDOMSOURCE The checks' random source: CsRandom(n + 42) (Python _rand).
            r = nuga.validations.CsRandom(converter.Dimensions + 42);
        end

        function x = getFloat64(rnd, lo, hi)
            %GETFLOAT64 lo + (hi - lo) * NextDouble() (Python _Rand.get_float64).
            x = lo + (hi - lo) * rnd.nextDouble();
        end

        function k = getInt32(rnd, lo, hi)
            %GETINT32 Next(lo, hi): uniform integer in [lo, hi) (Python _Rand.get_int32).
            k = rnd.nextIn(lo, hi);
        end

        function x = fro(m)
            %FRO Frobenius norm (Python _fro).
            m = double(m);
            x = norm(m(:));
        end

        function s = randomSimilitude(space, rnd, n)
            %RANDOMSIMILITUDE A random similitude with 1..n reflections and a scale in [0.25, 1.25).
            V = nuga.validations.WittMetricConverterValidations;
            k = V.getInt32(rnd, 1, n + 1);
            scale = V.getFloat64(rnd, 0.25, 1.25);
            s = space.randomSimilitude(rnd.Generator, k, scale);
        end

        function out = defaultOut()
            %DEFAULTOUT Python print: one line on the console.
            out = @(s) fprintf('%s\n', s);
        end
    end

    % ================================================================== checks
    methods (Static)
        function [wmw, mwm] = validateVectors(converter, out)
            %VALIDATEVECTORS Witt -> metric -> Witt and metric -> Witt -> metric round trips of vectors.
            V = nuga.validations.WittMetricConverterValidations;
            if nargin < 2, out = V.defaultOut(); end
            n = converter.Dimensions;
            rnd = V.randomSource(converter);
            wmw = nuga.validations.DataStatistics();
            mwm = nuga.validations.DataStatistics();
            for t = 1:V.TRIALS
                v1 = rnd.realVector(n) * V.getFloat64(rnd, -2, 2);
                v2 = rnd.realVector(n) * V.getFloat64(rnd, -2, 2);
                wmw.add(norm(converter.metricToWittVector(converter.wittToMetricVector(v1)) - v1));
                mwm.add(norm(converter.wittToMetricVector(converter.metricToWittVector(v2)) - v2));
            end
            out(V.statsString(wmw, 'Witt-Diag-Witt Vectors'));
            out(V.statsString(mwm, 'Diag-Witt-Diag Vectors'));
        end

        function [wmw, mwm] = validateColumnVectors(converter, out)
            %VALIDATECOLUMNVECTORS Round trips of n x k column matrices (k in 2..49, entries in [-2, 2)).
            V = nuga.validations.WittMetricConverterValidations;
            if nargin < 2, out = V.defaultOut(); end
            n = converter.Dimensions;
            rnd = V.randomSource(converter);
            wmw = nuga.validations.DataStatistics();
            mwm = nuga.validations.DataStatistics();
            for t = 1:V.TRIALS
                k1 = V.getInt32(rnd, 2, 50);
                v1 = -2 + 4 * rand(rnd.Generator, n, k1);
                k2 = V.getInt32(rnd, 2, 50);
                v2 = -2 + 4 * rand(rnd.Generator, n, k2);
                wmw.add(V.fro(converter.metricToWittColumnVectors(converter.wittToMetricColumnVectors(v1)) - v1));
                mwm.add(V.fro(converter.wittToMetricColumnVectors(converter.metricToWittColumnVectors(v2)) - v2));
            end
            out(V.statsString(wmw, 'Witt-Diag-Witt Column Vectors'));
            out(V.statsString(mwm, 'Diag-Witt-Diag Column Vectors'));
        end

        function [wmw, mwm] = validateSubspaces(converter, out)
            %VALIDATESUBSPACES Round trips of random subspaces (blade distance).
            V = nuga.validations.WittMetricConverterValidations;
            if nargin < 2, out = V.defaultOut(); end
            n = converter.Dimensions;
            rnd = V.randomSource(converter);
            ws = converter.BaseWittSpace;
            ds = converter.BaseMetricSpace;
            wmw = nuga.validations.DataStatistics();
            mwm = nuga.validations.DataStatistics();
            for t = 1:V.TRIALS
                v1 = ws.randomSubspace(V.getInt32(rnd, 0, n + 1), rnd.Generator, -2, 2);
                v2 = ds.randomSubspace(V.getInt32(rnd, 0, n + 1), rnd.Generator, -2, 2);
                wmw.add(v1.getBladeDistance(converter.metricToWittSubspace(converter.wittToMetricSubspace(v1))));
                mwm.add(v2.getBladeDistance(converter.wittToMetricSubspace(converter.metricToWittSubspace(v2))));
            end
            out(V.statsString(wmw, 'Witt-Diag-Witt Subspace'));
            out(V.statsString(mwm, 'Diag-Witt-Diag Subspace'));
        end

        function [wmw, mwm] = validateBivectors(converter, out)
            %VALIDATEBIVECTORS Round trips of random bivectors (getDistanceTo).
            V = nuga.validations.WittMetricConverterValidations;
            if nargin < 2, out = V.defaultOut(); end
            rnd = V.randomSource(converter);
            ws = converter.BaseWittSpace;
            ds = converter.BaseMetricSpace;
            wmw = nuga.validations.DataStatistics();
            mwm = nuga.validations.DataStatistics();
            for t = 1:V.TRIALS
                v1 = ws.randomBivector(rnd.Generator, -2, 2);
                v2 = ds.randomBivector(rnd.Generator, -2, 2);
                wmw.add(v1.getDistanceTo(converter.metricToWittBivector(converter.wittToMetricBivector(v1))));
                mwm.add(v2.getDistanceTo(converter.wittToMetricBivector(converter.metricToWittBivector(v2))));
            end
            out(V.statsString(wmw, 'Witt-Diag-Witt Bivector'));
            out(V.statsString(mwm, 'Diag-Witt-Diag Bivector'));
        end

        function [wmw, mwm] = validateSimilitudes(converter, out)
            %VALIDATESIMILITUDES Round trips of random similitudes (similarity matrices).
            V = nuga.validations.WittMetricConverterValidations;
            if nargin < 2, out = V.defaultOut(); end
            n = converter.Dimensions;
            rnd = V.randomSource(converter);
            ws = converter.BaseWittSpace;
            ds = converter.BaseMetricSpace;
            wmw = nuga.validations.DataStatistics();
            mwm = nuga.validations.DataStatistics();
            for t = 1:V.TRIALS
                v1 = V.randomSimilitude(ws, rnd, n);
                v2 = V.randomSimilitude(ds, rnd, n);
                rt1 = converter.metricToWittSimilitude(converter.wittToMetricSimilitude(v1));
                rt2 = converter.wittToMetricSimilitude(converter.metricToWittSimilitude(v2));
                wmw.add(V.fro(v1.getSimilarityMatrix() - rt1.getSimilarityMatrix()));
                mwm.add(V.fro(v2.getSimilarityMatrix() - rt2.getSimilarityMatrix()));
            end
            out(V.statsString(wmw, 'Witt-Diag-Witt Similitude'));
            out(V.statsString(mwm, 'Diag-Witt-Diag Similitude'));
        end

        function [wmw, mwm] = validateSimilitudeMatrices(converter, out)
            %VALIDATESIMILITUDEMATRICES similitudeFromSimilarityMatrix(S) reproduces S (Witt and canonical spaces).
            V = nuga.validations.WittMetricConverterValidations;
            if nargin < 2, out = V.defaultOut(); end
            n = converter.Dimensions;
            rnd = V.randomSource(converter);
            ws = converter.BaseWittSpace;
            ds = converter.BaseMetricSpace;
            wmw = nuga.validations.DataStatistics();
            mwm = nuga.validations.DataStatistics();
            for t = 1:V.TRIALS
                v1 = V.randomSimilitude(ws, rnd, n).getSimilarityMatrix();
                v2 = ws.similitudeFromSimilarityMatrix(v1).getSimilarityMatrix();
                v3 = V.randomSimilitude(ds, rnd, n).getSimilarityMatrix();
                v4 = ds.similitudeFromSimilarityMatrix(v3).getSimilarityMatrix();
                wmw.add(V.fro(v1 - v2));
                mwm.add(V.fro(v3 - v4));
            end
            out(V.statsString(wmw, 'Witt Mat-Sim-Mat Similitude'));
            out(V.statsString(mwm, 'Diag Mat-Sim-Mat Similitude'));
        end

        function [witt, diagonal, eucl] = validateEuclideanSimilitudeMatrices(converter, out)
            %VALIDATEEUCLIDEANSIMILITUDEMATRICES Similarity-matrix factorisation in the Witt, canonical and Euclidean spaces.
            %   Only for a Euclidean signature; otherwise the three outputs are [] (Python None).
            V = nuga.validations.WittMetricConverterValidations;
            if nargin < 2, out = V.defaultOut(); end
            witt = [];
            diagonal = [];
            eucl = [];
            if ~converter.BaseMetricSpace.IsEuclidean
                return;
            end
            n = converter.Dimensions;
            rnd = V.randomSource(converter);
            ws = converter.BaseWittSpace;
            ds = converter.BaseMetricSpace;
            es = nuga.EuclideanQuadraticSpace.euclidean(n, ws.Tolerances);
            spaces = {ws, ds, es};
            stats = {nuga.validations.DataStatistics(), nuga.validations.DataStatistics(), ...
                nuga.validations.DataStatistics()};
            for t = 1:V.TRIALS
                for k = 1:3
                    m = V.randomSimilitude(spaces{k}, rnd, n).getSimilarityMatrix();
                    stats{k}.add(V.fro(m - spaces{k}.similitudeFromSimilarityMatrix(m).getSimilarityMatrix()));
                end
            end
            labels = {'Witt Similitude Matrix', 'Diag Similitude Matrix', 'Eucl Similitude Matrix'};
            for k = 1:3
                out(V.statsString(stats{k}, labels{k}));
            end
            [witt, diagonal, eucl] = stats{:};
        end

        function d = validateQuadraticSpaceMatrices(converter, out)
            %VALIDATEQUADRATICSPACEMATRICES Frobenius distance of the Witt and Sylvester metric matrices.
            V = nuga.validations.WittMetricConverterValidations;
            if nargin < 2, out = V.defaultOut(); end
            d = V.fro(converter.BaseWittSpace.MetricMatrix - converter.BaseQuadraticSpace.MetricMatrix);
            out(sprintf('Witt-Quadratic metric matrix difference norm: %.5G', d));
        end

        function [wmw, mwm] = validateBivectorExp(converter, out)
            %VALIDATEBIVECTOREXP expAsMatrix of a Witt bivector and of its metric image agree through the converter.
            V = nuga.validations.WittMetricConverterValidations;
            if nargin < 2, out = V.defaultOut(); end
            rnd = V.randomSource(converter);
            ws = converter.BaseWittSpace;
            wmw = nuga.validations.DataStatistics();
            mwm = nuga.validations.DataStatistics();
            for t = 1:V.TRIALS
                biv1 = ws.randomBivector(rnd.Generator, -2, 2).normalize() / 2;
                biv2 = converter.wittToMetricBivector(biv1);
                exp1 = biv1.expAsMatrix();
                exp2 = biv2.expAsMatrix();
                wmw.add(V.fro(exp1 - converter.metricToWittMatrix(exp2)));
                mwm.add(V.fro(converter.wittToMetricMatrix(exp1) - exp2));
            end
            out(V.statsString(wmw, 'Witt Bivector Exp'));
            out(V.statsString(mwm, 'Diag Bivector Exp'));
        end

        function checks = ALL_CHECKS()
            %ALL_CHECKS Every check, in the Python order (1 x 9 cell of function handles).
            checks = {@nuga.validations.WittMetricConverterValidations.validateQuadraticSpaceMatrices, ...
                @nuga.validations.WittMetricConverterValidations.validateVectors, ...
                @nuga.validations.WittMetricConverterValidations.validateColumnVectors, ...
                @nuga.validations.WittMetricConverterValidations.validateSubspaces, ...
                @nuga.validations.WittMetricConverterValidations.validateBivectors, ...
                @nuga.validations.WittMetricConverterValidations.validateSimilitudes, ...
                @nuga.validations.WittMetricConverterValidations.validateSimilitudeMatrices, ...
                @nuga.validations.WittMetricConverterValidations.validateEuclideanSimilitudeMatrices, ...
                @nuga.validations.WittMetricConverterValidations.validateBivectorExp};
        end

        function configs = getSpaces(maxDim)
            %GETSPACES The C# converter list: struct array (Name, Converter) for n = 2..maxDim (default 12).
            %   Euclidean n >= 2, Minkowski n >= 4, Witt(n-2, 2) n >= 4, Witt(n-3, 3) n >= 6.
            if nargin < 1 || isempty(maxDim), maxDim = 12; end
            C = @nuga.converters.WittMetricConverter.witt;
            configs = struct('Name', {}, 'Converter', {});
            for n = 2:maxDim
                configs(end + 1) = struct('Name', 'Euclidean', ...
                    'Converter', nuga.converters.WittMetricConverter.euclidean(n)); %#ok<AGROW>
            end
            for n = 4:maxDim
                configs(end + 1) = struct('Name', 'Minkowski', ...
                    'Converter', nuga.converters.WittMetricConverter.minkowski(n)); %#ok<AGROW>
            end
            for n = 4:maxDim
                configs(end + 1) = struct('Name', sprintf('Witt(%d,2)', n - 2), 'Converter', C(n - 2, 2)); %#ok<AGROW>
            end
            for n = 6:maxDim
                configs(end + 1) = struct('Name', sprintf('Witt(%d,3)', n - 3), 'Converter', C(n - 3, 3)); %#ok<AGROW>
            end
        end

        function results = validateAll(maxDim, checks, out)
            %VALIDATEALL Run the checks on every converter of getSpaces(maxDim).
            %   validateAll(maxDim = 12, checks = 'default', out = print). checks: 'default' (only the
            %   bivector exponential, as in C#), 'all' or a cell of check function handles.
            %   Returns a struct array (Name, P, Q, Checks) in the converter order; Checks has one field
            %   per check (the MATLAB method name) holding its result: a DataStatistics pair as a
            %   1 x 2 cell, the three Euclidean statistics as a 1 x 3 cell ([] when skipped), the
            %   metric-matrix difference as a double.
            V = nuga.validations.WittMetricConverterValidations;
            if nargin < 1 || isempty(maxDim), maxDim = 12; end
            if nargin < 2 || isempty(checks), checks = 'default'; end
            if nargin < 3 || isempty(out), out = V.defaultOut(); end
            if ischar(checks) || isstring(checks)
                if strcmp(checks, 'default')
                    checks = {@nuga.validations.WittMetricConverterValidations.validateBivectorExp};
                elseif strcmp(checks, 'all')
                    checks = V.ALL_CHECKS();
                else
                    error('nuga:ValueError', 'checks must be ''default'', ''all'' or a cell of checks');
                end
            end
            out('Starting WittSpace validations...');
            results = struct('Name', {}, 'P', {}, 'Q', {}, 'Checks', {});
            configs = V.getSpaces(maxDim);
            for c = 1:numel(configs)
                name = configs(c).Name;
                converter = configs(c).Converter;
                space = converter.BaseWittSpace;
                out(sprintf('Validating %s space (dim=%d, p=%d, q=%d)', name, space.Dimensions, ...
                    space.PositiveDimensions, space.NegativeDimensions));
                out('');
                out(V.headerString('Validation'));
                entry = struct();
                for k = 1:numel(checks)
                    check = checks{k};
                    fname = func2str(check);
                    fname = fname(find(fname == '.', 1, 'last') + 1:end);
                    nout = nargout(check);
                    values = cell(1, nout);
                    [values{:}] = check(converter, out);
                    if nout == 1
                        entry.(fname) = values{1};
                    elseif all(cellfun(@isempty, values))
                        entry.(fname) = [];
                    else
                        entry.(fname) = values;
                    end
                end
                results(end + 1) = struct('Name', name, 'P', space.PositiveDimensions, ...
                    'Q', space.NegativeDimensions, 'Checks', entry); %#ok<AGROW>
                out(sprintf('  %s (p=%d, q=%d) validation passed.', name, space.PositiveDimensions, ...
                    space.NegativeDimensions));
                out('');
            end
            out('All WittSpace validations passed.');
            out('----------------------------------------------');
            out('');
        end
    end
end
