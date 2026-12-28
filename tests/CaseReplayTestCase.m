classdef (Abstract) CaseReplayTestCase < matlab.unittest.TestCase
    %CASEREPLAYTESTCASE Shared code of the tests that replay results of NuGApy.
    %   A file data_<name>.json has a list of cases with the fields name, in and out. A test method calls a function for each
    %   case; that function compares every field of out with check. See tools/reference/gen_calculus.py and its neighbours.

    properties
        Seen = {}       % the results of the present case that were compared
    end

    methods (Static)
        function s = spaceOf(d)
            %SPACEOF The space of a description with the field kind.
            switch d.kind
                case 'euclidean', s = nuga.EuclideanQuadraticSpace.euclidean(d.n);
                case 'signature', s = nuga.CanonicalQuadraticSpace.fromSignature(d.signature(1), d.signature(2), d.signature(3));
                case 'witt', s = nuga.WittQuadraticSpace.witt(d.signature(1), d.signature(2));
                otherwise, s = nuga.SylvesterQuadraticSpace.sylvester(d.metric);
            end
        end
    end

    methods
        function replay(tc, file, run)
            %REPLAY Call run(c) for every case c and check that every expected result was compared.
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            list = jsondecode(fileread(fullfile(here, ['data_' file '.json'])));
            if isstruct(list), list = num2cell(list); end
            for k = 1:numel(list)
                tc.Seen = {};
                run(list{k});
                left = setdiff(fieldnames(list{k}.out), tc.Seen);
                tc.verifyTrue(isempty(left), [list{k}.name ': not compared: ' strjoin(reshape(left, 1, []), ', ')]);
            end
        end

        function seed(tc, k)
            %SEED Start the random numbers of a test with the seed k.
            %   Afterwards the user has the generator from before the test again. Without this, rng(...) would be an error after the
            %   tests, because rand('state', k) turns on the old generators of MATLAB.
            before = rng;
            tc.addTeardown(@() rng(before));
            randn('state', k); rand('state', k); %#ok<RAND>
        end

        function check(tc, c, key, actual, tolerance)
            %CHECK Compare a result with c.out.(key), relative to its largest number or 1.
            tc.Seen{end + 1} = key;
            expected = nuga_byRows(c.out.(key));
            actual = nuga_byRows(actual);
            label = [c.name ': ' key];
            tc.verifyTrue(numel(actual) == numel(expected), sprintf('%s: %d numbers instead of %d', label, numel(actual), numel(expected)));
            if numel(actual) ~= numel(expected) || isempty(actual), return; end
            scale = max([1; abs(expected(isfinite(expected)))]);
            same = actual == expected | (isnan(actual) & isnan(expected));
            difference = abs(actual - expected) / scale;
            difference(same) = 0;
            tc.verifyTrue(max(difference) <= tolerance, sprintf('%s: difference %.2e', label, max(difference)));
        end

        function checkResult(tc, c, key, f, tolerance)
            %CHECKRESULT As check for the result of f(), which must be an error if the expected value is 'error'.
            if ischar(c.out.(key))
                tc.Seen{end + 1} = key;
                failed = false;
                try
                    f();
                catch
                    failed = true;
                end
                tc.verifyTrue(failed, [c.name ': ' key ': an error was expected']);
            else
                tc.check(c, key, f(), tolerance);
            end
        end

        function checkError(tc, f, label)
            %CHECKERROR The call f() must raise an error of the library.
            failed = false;
            try
                f();
            catch problem
                failed = strncmp(problem.identifier, 'nuga:', 5);
            end
            tc.verifyTrue(failed, label);
        end
    end
end

function v = nuga_byRows(x)
%NUGA_BYROWS The numbers of a result, matrices by rows as in the files.
if isa(x, 'nuga.algebra.Multivector')
    v = x.toArray();
    v = v(:);
elseif isa(x, 'nuga.calculus.ScalarJet')
    v = x.Coefficients(:);
elseif isa(x, 'nuga.calculus.VectorTangent')
    v = [x.Value; x.Rates(:)];
elseif isa(x, 'nuga.calculus.BivectorTangent')
    v = [nuga_byRows(x.Value); nuga_byRows(permute(x.Rates, [3 1 2]))];
elseif isa(x, 'nuga.calculus.Tangent')
    v = nuga_byRows([{x.Value}, arrayfun(@(k) x.derivative(k), 1:x.DirectionCount, 'UniformOutput', false)]);
elseif isa(x, 'nuga.calculus.QuadraticSubspaceRate')
    X = x.toMultivector();
    v = nuga_byRows(X.toArray(x.Subspace.SpaceDimensions));
elseif isa(x, 'nuga.calculus.QuadraticSimilitudeRate')
    v = nuga_byRows(x.getSimilarityMatrixRate());
elseif isa(x, 'nuga.QuadraticSubspace')
    X = nuga.algebra.Convert.fromSubspace(x);
    v = [x.Grade; reshape(X.toArray(x.SpaceDimensions), [], 1)];
elseif isa(x, 'nuga.QuadraticBivector')
    v = reshape(x.CoefficientsMatrix.', [], 1);
elseif isa(x, 'nuga.QuadraticSimilitude')
    v = reshape(x.getSimilarityMatrix().', [], 1);
elseif isstruct(x)
    if isscalar(x)
        v = nuga_byRows(struct2cell(x));
    else
        v = nuga_byRows(num2cell(x));
    end
elseif iscell(x)
    parts = cellfun(@nuga_byRows, x(:), 'UniformOutput', false);
    v = [zeros(0, 1); vertcat(parts{:})];
elseif ischar(x)
    v = zeros(0, 1);
else
    x = double(x);
    if ~isreal(x)
        x = cat(ndims(x) + 1 - (iscolumn(x)), real(x), imag(x));
    end
    v = reshape(permute(x, ndims(x):-1:1), [], 1);
end
end
