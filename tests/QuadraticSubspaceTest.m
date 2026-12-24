classdef QuadraticSubspaceTest < matlab.unittest.TestCase
    %QUADRATICSUBSPACETEST nuga.QuadraticSubspace and its family subclasses against NuGApy reference data.
    %   The data (tests/data_quadratic_subspace.mat) comes from
    %   tools/reference/gen_quadratic_subspace.py: for Euclidean, Canonical (Minkowski,
    %   indefinite, negative definite, degenerate, conformal), Witt and Sylvester spaces it
    %   holds blades (orthonormal basis + weight, built with assumeOrthonormal so the stored
    %   bits agree: random, metric-definite, mixed-signature, null and radical blades),
    %   vectors and matrices, and a table of operations with their NuGApy results. Blades are
    %   compared through their Pluecker coordinates (weight times the k x k minors of the
    %   basis), numbers to ~1e-12 relative, text exactly, errors by their Python exception
    %   class (nuga:<Class>). A case whose space class is not available yet is skipped
    %   (assumption failure), not failed.

    properties
        R
    end

    properties (TestParameter)
        CaseName = {'euc3', 'euc4', 'mink4', 'can3', 'neg3', 'deg4', 'cga5', 'witt21', 'witt22', 'syl4'}
    end

    properties (Constant)
        RelTol = 1e-12        % default relative tolerance
        LooseTol = 1e-8       % mode 'l': results that amplify rounding (ill-conditioned decompose, sqrt of ~0)
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.R = load(fullfile(here, 'data_quadratic_subspace.mat'));
        end
    end

    methods (Test)
        function referenceTable(tc, CaseName)
            c = tc.R.(CaseName);
            space = QuadraticSubspaceTest.makeSpace(tc, c);
            env = QuadraticSubspaceTest.makeEnv(space, c);
            failures = {};
            for row = 1:size(c.ops, 1)
                op = c.ops(row, :);
                nout = str2double(op{6});
                mode = op{7};
                try
                    got = QuadraticSubspaceTest.runOp(space, env, op{1}, op{2}, op(3:5), nout);
                    enc = QuadraticSubspaceTest.encode(got, nout);
                catch ME
                    enc = struct('t', 'e', 'v', QuadraticSubspaceTest.errorName(ME), 'msg', ME.message);
                end
                [ok, why] = QuadraticSubspaceTest.compare(c.res{row}, enc, mode);
                if ~ok
                    failures{end + 1} = sprintf('%s %s(%s; %s,%s,%s): %s', CaseName, op{1}, op{2}, op{3}, op{4}, op{5}, why); %#ok<AGROW>
                end
            end
            tc.verifyEmpty(failures, sprintf('%s: %d of %d operations differ:\n%s', CaseName, numel(failures), ...
                size(c.ops, 1), strjoin(failures(1:min(end, 60)), newline)));
        end

        function cgaText(tc)
            tc.assumeTrue(exist('nuga.CanonicalQuadraticSpace', 'class') == 8, 'nuga.CanonicalQuadraticSpace is not available');
            sp = nuga.CanonicalQuadraticSpace.canonical([1 1 1 -1]);
            % e_o = (e- - e+) / 2 and e_inf = e+ + e- in the e+/e- basis
            eo = sp.vector([0; 0; -0.5; 0.5]);
            ei = sp.vector([0; 0; 1; 1]);
            tc.verifyEqual(eo.getCgaVectorEoScalar(), 1.0, 'AbsTol', 1e-14);
            tc.verifyEqual(eo.getCgaVectorEiScalar(), 0.0, 'AbsTol', 1e-14);
            tc.verifyEqual(ei.getCgaVectorEiScalar(), 1.0, 'AbsTol', 1e-14);
            tc.verifyEqual(eo.toCgaEoiText(), '<o>');
            tc.verifyEqual(ei.toCgaEoiText(), ['<' char(8734) '>']);
            tc.verifyEqual(ei.toCgaEoiLatex(), '\boldsymbol{e}_{\infty}');
            tc.verifyEqual(ei.toCgaEpnText(), '<p> + <n>');
            b = sp.subspace([1 0; 0 1; 0 0; 0 0], 0.6, true);
            tc.verifyEqual(b.toCgaEoiLatex(), '\frac{3.0}{5} \boldsymbol{e}_{1,2}');
            tc.verifyEqual(b.repr(), 'CanonicalSubspace(0.6 <1,2>)');
            tc.verifyEqual(nuga.CanonicalSubspace.pythonFloatRepr(7), '7.0');
            tc.verifyEqual(nuga.CanonicalSubspace.pythonFloatRepr(1e17), '1e+17');
            tc.verifyError(@() nuga.CanonicalSubspace.fromVectors(sp, {}), 'nuga:ValueError');
        end

        function classFactories(tc)
            % Python classmethod factories build cls(...): every family class returns its own type.
            tc.assumeTrue(exist('nuga.WittQuadraticSpace', 'class') == 8, 'nuga.WittQuadraticSpace is not available');
            sp = nuga.WittQuadraticSpace.witt(2, 1);
            a = nuga.WittSubspace.fromColumnVectors(sp, [1 0; 0 1; 1 1], 2.0);
            b = nuga.WittSubspace.fromVectors(sp, {[1 0 1], [0; 1; 1]}, 2.0);
            c = nuga.WittSubspace.fromPoints(sp, [1 0 1; 2 0 2; 0 1 1].', 5);
            tc.verifyClass(a, 'nuga.WittSubspace');
            tc.verifyClass(b, 'nuga.WittSubspace');
            tc.verifyClass(c, 'nuga.WittSubspace');
            tc.verifyTrue(a.isSameSubspace(b));
            tc.verifyClass(nuga.QuadraticSubspace.fromColumnVectors(sp, [1; 0; 0]), 'nuga.QuadraticSubspace');
            tc.verifyError(@() nuga.QuadraticSubspace([], eye(3)), 'nuga:ValueError');
            d = a.MetricGramMatrixDeterminant;
            tc.verifyEqual(size(d), [1, 2]);
            tc.verifyEqual(a.magnitudeSquared(), nuga.QuadraticSubspace.weightedDeterminant(a.Weight, a.Weight, a.GramDeterminantData));
        end
    end

    % =====================================================================
    methods (Static)
        function space = makeSpace(tc, c)
            kind = char(c.kind);
            p = double(c.params(:)).';
            switch kind
                case 'euclidean'
                    cls = 'nuga.EuclideanQuadraticSpace';
                case 'canonical'
                    cls = 'nuga.CanonicalQuadraticSpace';
                case 'witt'
                    cls = 'nuga.WittQuadraticSpace';
                case 'sylvester'
                    cls = 'nuga.SylvesterQuadraticSpace';
            end
            tc.assumeTrue(exist(cls, 'class') == 8, sprintf('%s is not available', cls));
            switch kind
                case 'euclidean'
                    space = nuga.EuclideanQuadraticSpace.euclidean(p(1));
                case 'canonical'
                    space = nuga.CanonicalQuadraticSpace.canonical(p);
                case 'witt'
                    space = nuga.WittQuadraticSpace.witt(p(1), p(2));
                case 'sylvester'
                    space = nuga.SylvesterQuadraticSpace.minkowski(p(1));
            end
        end

        function env = makeEnv(space, c)
            env = struct();
            names = fieldnames(c.data);
            for i = 1:numel(names)
                env.(names{i}) = c.data.(names{i});
            end
            names = fieldnames(c.blades);
            for i = 1:numel(names)
                b = c.blades.(names{i});
                q = b.Q;
                if isempty(q)
                    q = zeros(space.Dimensions, 0);
                end
                env.(names{i}) = space.subspace(q, b.w, true);
            end
            env.SPACE = space;
        end

        function v = resolve(env, a)
            if isempty(a)
                v = [];
            elseif a(1) == '#'
                v = str2double(a(2:end));
            elseif a(1) == '['
                parts = strsplit(a(2:end - 1), ',');
                v = cellfun(@(p) env.(p), parts, 'UniformOutput', false);
            else
                v = env.(a);
            end
        end

        function out = runOp(space, env, op, selfName, args, nout)
            args = args(~cellfun(@isempty, args));
            vals = cellfun(@(a) QuadraticSubspaceTest.resolve(env, a), args, 'UniformOutput', false);
            if ~isempty(selfName)
                obj = env.(selfName);
            end
            subCls = class(space.scalar(1.0));
            out = cell(1, nout);
            switch op
                case {'plus', 'minus', 'mtimes'}
                    out{1} = feval(op, obj, vals{1});
                case 'uminus'
                    out{1} = -obj;
                case 'ctor'
                    out{1} = feval(subCls, space, vals{:});
                case {'fromColumnVectors', 'fromVectors', 'fromPoints'}
                    out{1} = feval([subCls '.' op], space, vals{:});
                case 'static.weightedDeterminant'
                    w = vals{1};
                    out{1} = nuga.QuadraticSubspace.weightedDeterminant(w(1), w(2), nuga.kernels.DeterminantData(w(3), w(4)));
                case 'repr'
                    out{1} = obj.repr();
                case 'orthoGram'
                    x = obj.getMetricOrthogonalBasis();
                    out{1} = x.' * space.getMetricWeightedColumnVectors(x);
                case 'kabschAction'
                    out{1} = obj.getOptimalBasisRotationMatrix(vals{1}) * obj.BasisMatrix;
                otherwise
                    if op(1) == '.'
                        out{1} = obj.(op(2:end));
                    else
                        [out{:}] = obj.(op)(vals{:});
                    end
            end
        end

        function e = encode(out, nout)
            if nout == 1
                e = QuadraticSubspaceTest.encodeValue(out{1});
            else
                items = cell(nout, 1);
                for i = 1:nout
                    items{i} = QuadraticSubspaceTest.encodeValue(out{i});
                end
                e = struct('t', 't', 'items', {items});
            end
        end

        function e = encodeValue(x)
            if isa(x, 'nuga.GrassmannSubspace')
                e = struct('t', 'b', 'g', x.SubspaceDimensions, 'pl', x.Weight * QuadraticSubspaceTest.minors(x.BasisMatrix));
            elseif isa(x, 'nuga.GrassmannSimilitude')
                e = struct('t', 'n', 'v', x.ReflectionVectorsMatrix);
            elseif iscell(x)
                items = cellfun(@QuadraticSubspaceTest.encodeValue, x(:), 'UniformOutput', false);
                e = struct('t', 'l', 'items', {items});
            elseif ischar(x) || isstring(x)
                e = struct('t', 's', 'v', char(x));
            elseif isnumeric(x) || islogical(x)
                e = struct('t', 'n', 'v', double(x));
            else
                error('test:encode', 'cannot encode %s', class(x));
            end
        end

        function p = minors(q)
            [n, k] = size(q);
            if k == 0
                p = 1.0;
                return;
            end
            if k == n
                combos = 1:n;
            else
                combos = nchoosek(1:n, k);
            end
            p = zeros(size(combos, 1), 1);
            for i = 1:size(combos, 1)
                p(i) = det(q(combos(i, :), :));
            end
        end

        function name = errorName(ME)
            if startsWith(ME.identifier, 'nuga:')
                name = extractAfter(ME.identifier, 'nuga:');
            else
                name = ['MATLAB<' ME.identifier '>'];
            end
        end

        function [ok, why] = compare(ref, got, mode)
            ok = true;
            why = '';
            if strcmp(ref.t, 'e')
                if ~strcmp(got.t, 'e') || ~strcmp(got.v, ref.v)
                    ok = false;
                    why = sprintf('expected %s error (%s), got %s', ref.v, ref.msg, QuadraticSubspaceTest.describe(got));
                elseif isfield(ref, 'msg') && ~strcmp(strtrim(char(got.msg)), strtrim(char(ref.msg)))
                    ok = false;
                    why = sprintf('message ''%s'' instead of ''%s''', got.msg, ref.msg);
                end
                return;
            end
            if strcmp(got.t, 'e')
                ok = false;
                why = sprintf('unexpected error %s: %s', got.v, got.msg);
                return;
            end
            if strcmp(mode, 'l')
                rtol = QuadraticSubspaceTest.LooseTol;
            else
                rtol = QuadraticSubspaceTest.RelTol;
            end
            switch ref.t
                case 'b'
                    if ~strcmp(got.t, 'b') || got.g ~= ref.g
                        ok = false;
                        why = sprintf('expected grade-%d blade, got %s', ref.g, QuadraticSubspaceTest.describe(got));
                        return;
                    end
                    pr = ref.pl(:);
                    pg = got.pl(:);
                    tol = rtol * max(1, max(abs(pr)));
                    err = max(abs(pg - pr));
                    if strcmp(mode, 'u')
                        err = min(err, max(abs(pg + pr)));
                    end
                    if ~(err <= tol)
                        ok = false;
                        why = sprintf('Pluecker coordinates differ by %.3g (tol %.3g)', err, tol);
                    end
                case {'n', 'x'}
                    if ~strcmp(got.t, 'n')
                        ok = false;
                        why = sprintf('expected a number, got %s', QuadraticSubspaceTest.describe(got));
                        return;
                    end
                    rv = double(ref.v);
                    gv = double(got.v);
                    if isempty(rv) && isempty(gv)
                        return;
                    end
                    if isvector(rv) && isvector(gv) && numel(rv) == numel(gv)
                        rv = rv(:);
                        gv = gv(:);
                    end
                    if ~isequal(size(rv), size(gv))
                        ok = false;
                        why = sprintf('size %s instead of %s', mat2str(size(gv)), mat2str(size(rv)));
                        return;
                    end
                    if ~isequal(isnan(rv), isnan(gv))
                        ok = false;
                        why = 'NaN pattern differs';
                        return;
                    end
                    rv(isnan(rv)) = 0;
                    gv(isnan(gv)) = 0;
                    if strcmp(ref.t, 'x')
                        if ~isequal(rv, gv)
                            ok = false;
                            why = sprintf('expected %s, got %s', mat2str(rv), mat2str(gv));
                        end
                        return;
                    end
                    infR = isinf(rv);
                    if ~isequal(infR, isinf(gv)) || ~isequal(rv(infR), gv(infR))
                        ok = false;
                        why = 'Inf pattern differs';
                        return;
                    end
                    rv(infR) = 0;
                    gv(infR) = 0;
                    tol = rtol * max(1, max(abs(rv(:))));
                    err = max(abs(gv(:) - rv(:)));
                    if ~(err <= tol)
                        ok = false;
                        why = sprintf('values differ by %.3g (tol %.3g): %s vs %s', err, tol, ...
                            mat2str(gv(:).', 6), mat2str(rv(:).', 6));
                    end
                case 's'
                    if ~strcmp(got.t, 's') || ~strcmp(got.v, ref.v)
                        ok = false;
                        why = sprintf('text ''%s'' instead of ''%s''', QuadraticSubspaceTest.describe(got), ref.v);
                    end
                case {'t', 'l'}
                    items = ref.items;
                    if ~iscell(items)
                        items = num2cell(items);
                    end
                    if ~isfield(got, 'items') || numel(got.items) ~= numel(items)
                        ok = false;
                        why = sprintf('expected %d items, got %s', numel(items), QuadraticSubspaceTest.describe(got));
                        return;
                    end
                    for i = 1:numel(items)
                        [ok, why] = QuadraticSubspaceTest.compare(items{i}, got.items{i}, mode);
                        if ~ok
                            why = sprintf('item %d: %s', i, why);
                            return;
                        end
                    end
            end
        end

        function s = describe(e)
            switch e.t
                case 'e'
                    s = ['error ' e.v ': ' e.msg];
                case 'b'
                    s = sprintf('grade-%d blade', e.g);
                case 's'
                    s = e.v;
                case 'n'
                    s = sprintf('number %s', mat2str(e.v, 6));
                otherwise
                    s = e.t;
            end
        end
    end
end
