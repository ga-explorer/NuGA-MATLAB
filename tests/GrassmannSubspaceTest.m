classdef GrassmannSubspaceTest < matlab.unittest.TestCase
    %GRASSMANNSUBSPACETEST nuga.GrassmannSubspace against NuGApy reference data.
    %   The data (tests/data_grassmann_subspace.mat) comes from
    %   tools/reference/gen_grassmann_subspace.py: for spaces of dimension 2..6 it holds
    %   blades (orthonormal basis + weight, built with assumeOrthonormal so the stored bits
    %   agree), vectors and matrices, and a table of operations with their NuGApy results.
    %   Blades are compared through their Pluecker coordinates (weight times the k x k
    %   minors of the basis), never through raw bases; numbers to ~1e-12 relative; text
    %   exactly; errors by their Python exception class (nuga:<Class>).

    properties
        R
    end

    properties (Constant)
        RelTol = 1e-12        % default relative tolerance
        LooseTol = 1e-8       % iterative algorithms (Karcher mean)
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.R = load(fullfile(here, 'data_grassmann_subspace.mat'));
        end
    end

    methods (Test)
        function referenceTable(tc)
            for n = reshape(tc.R.dims, 1, [])
                c = tc.R.(sprintf('case%d', n));
                space = nuga.GrassmannSpace.grassmann(n);
                env = GrassmannSubspaceTest.makeEnv(space, c);
                failures = {};
                for row = 1:size(c.ops, 1)
                    op = c.ops(row, :);
                    nout = str2double(op{6});
                    mode = op{7};
                    try
                        got = GrassmannSubspaceTest.runOp(space, env, op{1}, op{2}, op(3:5), nout);
                        enc = GrassmannSubspaceTest.encode(got, nout);
                    catch ME
                        enc = struct('t', 'e', 'v', GrassmannSubspaceTest.errorName(ME), 'msg', ME.message);
                    end
                    if strcmp(op{1}, 'isValid') && strcmp(op{3}, '#1e-30')
                        % A tolerance below eps asks if Q'*Q is I to the last bit, which depends on the
                        % BLAS library. Only the call itself is tested.
                        ok = isscalar(got{1}) && islogical(got{1});
                        why = 'expected a logical scalar';
                    else
                        [ok, why] = GrassmannSubspaceTest.compare(c.res{row}, enc, mode);
                    end
                    if ~ok
                        failures{end + 1} = sprintf('n=%d %s(%s; %s,%s,%s): %s', n, op{1}, op{2}, op{3}, op{4}, op{5}, why); %#ok<AGROW>
                    end
                end
                tc.verifyEmpty(failures, sprintf('n = %d: %d of %d operations differ:\n%s', n, numel(failures), ...
                    size(c.ops, 1), strjoin(failures(1:min(end, 60)), newline)));
            end
        end

        function textOutput(tc)
            sp = nuga.GrassmannSpace.grassmann(3);
            a = sp.subspace([1 0; 0 1; 0 0], 2.0, true);
            tc.verifyEqual(a.toGaText(), '2 <1,2>');
            tc.verifyEqual(a.toGaText({'x', 'y', 'z'}), '2 <x,y>');
            tc.verifyEqual(a.toGaText("xyz"), '2 <x,y>');
            tc.verifyEqual(a.toGaLatex('xyz'), '2 \boldsymbol{e}_{x,y}');
            b = sp.subspace([1; 1; 0], 0.25);
            tc.verifyEqual(b.toGaText(), '0.25 <1> + 0.25 <2>');
            tc.verifyEqual(b.toGaLatex(), '\frac{1}{4} \boldsymbol{e}_{1} + \frac{1}{4} \boldsymbol{e}_{2}');
            tc.verifyEqual(sp.scalar(-3).toGaText(), '-3');
            tc.verifyEqual(sp.scalarZero().toGaText(), '0');
            tc.verifyEqual(a.repr(), 'GrassmannSubspace(grade=2, weight=2, n=3)');
            tc.verifyError(@() a.toGaText({'x', 'y'}), 'nuga:RuntimeError');
            txt = evalc('disp(a)');
            tc.verifyEqual(strtrim(txt), '2 <1,2>');
            d = a.getGaBasisScalarDictionary();
            tc.verifyEqual(size(d), [1, 1]);
            tc.verifyEqual(d(1).Indices, [1 2]);
            tc.verifyEqual(d(1).Value, 2.0);
        end

        function operatorsAndErrors(tc)
            sp = nuga.GrassmannSpace.grassmann(3);
            v = sp.vector([1; 2; 2]);
            tc.verifyEqual(v.Weight, 3.0, 'AbsTol', 1e-15);
            s1 = 2 * v; s2 = v * 2; s3 = v .* 2; s4 = 2 .* v; s5 = v / 2; s6 = v ./ 2;
            tc.verifyEqual([s1.Weight, s2.Weight, s3.Weight, s4.Weight], 6.0 * ones(1, 4), 'AbsTol', 1e-15);
            tc.verifyEqual([s5.Weight, s6.Weight], [1.5, 1.5], 'AbsTol', 1e-15);
            p = v + [1 0 0];          % a row vector is accepted
            tc.verifyEqual(p.toVector(), [2; 2; 2], 'AbsTol', 1e-14);
            q = [1; 0; 0] - v;        % __rsub__
            tc.verifyEqual(q.toVector(), [0; -2; -2], 'AbsTol', 1e-14);
            t = 1.5 - sp.scalar(2);   % __rsub__ with a scalar
            tc.verifyEqual(t.Weight, -0.5);
            u = +v; tc.verifyTrue(u == v);
            tc.verifyError(@() v * v, 'nuga:TypeError');
            tc.verifyError(@() 2 / v, 'nuga:TypeError');
            tc.verifyError(@() v / 0, 'nuga:ZeroDivisionError');
            tc.verifyError(@() v + sp.pseudoscalar(), 'nuga:RuntimeError');
            tc.verifyError(@() sp.subspace([1 0; 0 1], 1.0), 'nuga:ValueError');
            tc.verifyError(@() nuga.GrassmannSubspace(sp, [NaN; 0; 0]), 'nuga:ValueError');
            tc.verifyError(@() v.basisVector(2), 'nuga:IndexError');
            tc.verifyError(@() v.factorOutVector([0; 0; 1]), 'nuga:RuntimeError');
        end

        function factoriesAndInputForms(tc)
            sp = nuga.GrassmannSpace.grassmann(4);
            vs = {[1 0 0 0], [0; 1; 1; 0]};
            a = nuga.GrassmannSubspace.fromVectors(sp, vs, 2.0);
            b = nuga.GrassmannSubspace.fromVectors(sp, [vs{1}.', vs{2}], 2.0);
            c = nuga.GrassmannSubspace.fromColumnVectors(sp, [vs{1}.', vs{2}], 2.0);
            tc.verifyTrue(a.isSameSubspace(b));
            tc.verifyTrue(a.isSameSubspace(c));
            tc.verifyEqual(a.Weight, 2 * sqrt(2), 'AbsTol', 1e-14);
            pts = [1 0 0 0; 2 0 0 0; 0 1 0 0].';
            f = nuga.GrassmannSubspace.fromPoints(sp, pts, 5);
            g = nuga.GrassmannSubspace.fromPoints(sp, num2cell(pts, 1), 5);
            tc.verifyEqual(f.Grade, 2);
            tc.verifyTrue(f.isSameSubspace(g));
            % rotation planes: struct array or cell array of {u, v, angle}
            planes = struct('U', {[1; 0; 0; 0]}, 'V', {[0; 1; 0; 0]}, 'Angle', {pi / 2});
            r1 = a.rotateUsing(planes);
            r2 = a.rotateUsing({{[1; 0; 0; 0], [0; 1; 0; 0], pi / 2}});
            tc.verifyTrue(r1.isSameSubspace(r2));
            tc.verifyTrue(a.rotateUsing([]).isSameSubspace(a));
            % direct sum: varargin or one cell array
            e3 = sp.basisSubspace(3); e4 = sp.basisSubspace(4);
            d1 = sp.basisSubspace(1).directSum(sp.basisSubspace(2), e3, e4);
            d2 = sp.basisSubspace(1).directSum({sp.basisSubspace(2), e3, e4});
            tc.verifyTrue(d1.isSameSubspace(sp.pseudoscalar()));
            tc.verifyTrue(d2.isSameSubspace(sp.pseudoscalar()));
            % properties
            tc.verifyTrue(a.BaseSpace == sp);
            tc.verifyTrue(a.BaseGrassmannSpace == sp);
            tc.verifyEqual(a.MetricEntryScale, 1.0);
            tc.verifyEqual(a.MetricGramMatrix, eye(2));
            tc.verifyEqual(a.WeightedMetricGramMatrix, eye(2) * 2 * sqrt(2), 'AbsTol', 1e-14);
            tc.verifyEqual([a.SpaceDimensions, a.SubspaceDimensions, a.DualSubspaceDimensions, a.Grade], [4 2 2 2]);
            tc.verifyEqual(a.Tolerances.Zero, sp.Tolerances.Zero);
        end

        function randomizedBasis(tc)
            rs = RandStream('mt19937ar', 'Seed', 7);
            sp = nuga.GrassmannSpace.grassmann(5);
            a = sp.subspace(randn(rs, 5, 3), -1.4);
            for trial = 1:5
                b = a.randomizeBasis(rs);
                tc.verifyTrue(b.isSameSubspace(a), 'randomizeBasis keeps the blade');
                tc.verifyTrue(b.isValid());
                c = a.randomizeBasis(rs, true);
                tc.verifyTrue(c.isSameUnorientedSubspace(a), 'ignoreOrientation keeps the unoriented blade');
            end
            v = sp.vector(randn(rs, 5, 1));
            tc.verifyTrue(v.randomizeBasis(rs).isSameSubspace(v));
            tc.verifyTrue(sp.scalar(2).randomizeBasis(rs).isSameSubspace(sp.scalar(2)));
            % spanning vectors rebuild the blade
            sv = a.spanningVectors();
            tc.verifyTrue(sp.subspace(sv).isSameSubspace(a));
            parts = a.spanningVectorsAsSubspaces();
            tc.verifyTrue(parts{1}.gaOp(parts{2}).gaOp(parts{3}).isSameSubspace(a));
            parts = a.basisVectorsAsSubspaces();
            tc.verifyTrue(parts{1}.gaOp(parts{2}).gaOp(parts{3}).isSameSubspace(a.withWeight(1.0)));
        end

        function staticHelpers(tc)
            G = 'nuga.GrassmannSubspace';
            tc.verifyEqual(feval([G '.identityOfOrder'], 0), zeros(0, 0));
            D = 'nuga.kernels.DeterminantData';
            tc.verifyEqual(feval([D '.scaledProduct'], [1e200, 1e200, 1e-300]), 1e100, 'RelTol', 1e-14);
            tc.verifyEqual(feval([G '.determinantData'], zeros(0, 0), 0.0).toRow(), [1, 0, 1]);
            tc.verifyEqual(feval([G '.determinantData'], [1 2; 2 4], 1e-12).toRow(), [0, -Inf, 0]);
            det = nuga.kernels.DeterminantData(1.0, 1030);     % 2^1030 itself is not representable
            tc.verifyEqual(nuga.GrassmannSubspace.weightedDeterminant(2.0^-520, 2.0^-500, det), 1024.0);
            tc.verifyEqual(nuga.GrassmannSubspace.diagOf(ones(3, 1)), 1);
            tc.verifyEqual(nuga.GrassmannSubspace.diagOf(ones(1, 3)), 1);
        end
    end

    % =====================================================================
    methods (Static)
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
            env.planes = struct('U', {c.data.planeU}, 'V', {c.data.planeV}, 'Angle', {c.data.planeAngle});
        end

        function v = resolve(env, a)
            if isempty(a)
                v = [];
            elseif a(1) == '#'
                v = str2double(a(2:end));
            elseif a(1) == '['
                parts = strsplit(a(2:end - 1), ',');
                v = cellfun(@(p) env.(p), parts, 'UniformOutput', false);
            elseif strcmp(a, '@pos')
                v = @(x) x(1) > 0.0;
            elseif strcmp(a, '@true')
                v = @(x) true;
            elseif strcmp(a, '@false')
                v = @(x) false;
            else
                v = env.(a);
            end
        end

        function out = runOp(space, env, op, selfName, args, nout)
            args = args(~cellfun(@isempty, args));
            vals = cellfun(@(a) GrassmannSubspaceTest.resolve(env, a), args, 'UniformOutput', false);
            if ~isempty(selfName)
                obj = env.(selfName);
            end
            out = cell(1, nout);
            switch op
                case {'plus', 'minus', 'mtimes', 'mrdivide'}
                    out{1} = feval(op, obj, vals{1});
                case {'uminus', 'uplus'}
                    out{1} = feval(op, obj);
                case 'rplus'
                    out{1} = vals{1} + obj;
                case 'rminus'
                    out{1} = vals{1} - obj;
                case 'rmtimes'
                    out{1} = vals{1} * obj;
                case 'ctor'
                    out{1} = nuga.GrassmannSubspace(space, vals{:});
                case 'fromColumnVectors'
                    out{1} = nuga.GrassmannSubspace.fromColumnVectors(space, vals{:});
                case 'fromVectors'
                    out{1} = nuga.GrassmannSubspace.fromVectors(space, vals{:});
                case 'fromPoints'
                    out{1} = nuga.GrassmannSubspace.fromPoints(space, vals{:});
                case 'static.determinantData'
                    det = nuga.GrassmannSubspace.determinantData(vals{1}, space.Tolerances.Zero);
                    out = num2cell(det.toRow());
                case 'static.robustInvert'
                    out{1} = nuga.GrassmannSubspace.robustInvert(vals{1}, space.Tolerances);
                case 'static.determinantSign'
                    out{1} = nuga.GrassmannSubspace.determinantSign(vals{1}, space.Tolerances.Zero);
                case 'static.identityOfOrder'
                    out{1} = nuga.GrassmannSubspace.identityOfOrder(vals{1});
                case 'static.scaledProduct'
                    out{1} = nuga.kernels.DeterminantData.scaledProduct(vals{1});
                case 'static.weightedDeterminant'
                    w = vals{1};
                    out{1} = nuga.GrassmannSubspace.weightedDeterminant(w(1), w(2), nuga.kernels.DeterminantData(w(3), w(4)));
                case 'kabschAction'
                    out{1} = obj.getOptimalBasisRotationMatrix(vals{1}) * obj.BasisMatrix;
                case 'rotateUsing'
                    out{1} = obj.rotateUsing(env.planes);
                case 'directSumList'
                    out{1} = obj.directSum(vals{1});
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
                e = GrassmannSubspaceTest.encodeValue(out{1});
            else
                items = cell(nout, 1);
                for i = 1:nout
                    items{i} = GrassmannSubspaceTest.encodeValue(out{i});
                end
                e = struct('t', 't', 'items', {items});
            end
        end

        function e = encodeValue(x)
            if isa(x, 'nuga.GrassmannSubspace')
                e = struct('t', 'b', 'g', x.SubspaceDimensions, 'pl', x.Weight * GrassmannSubspaceTest.minors(x.BasisMatrix));
            elseif isa(x, 'nuga.GrassmannSimilitude')
                e = struct('t', 'n', 'v', x.ReflectionVectorsMatrix);
            elseif isstruct(x) && all(isfield(x, {'Indices', 'Value'}))
                if isempty(x)
                    v = zeros(0, 1);
                else
                    v = [vertcat(x.Indices), [x.Value].'];
                end
                e = struct('t', 'n', 'v', v);
            elseif iscell(x)
                items = cellfun(@GrassmannSubspaceTest.encodeValue, x(:), 'UniformOutput', false);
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
                    why = sprintf('expected %s error, got %s', ref.v, GrassmannSubspaceTest.describe(got));
                end
                return;
            end
            if strcmp(got.t, 'e')
                ok = false;
                why = sprintf('unexpected error %s: %s', got.v, got.msg);
                return;
            end
            if strcmp(mode, 'l')
                rtol = GrassmannSubspaceTest.LooseTol;
            else
                rtol = GrassmannSubspaceTest.RelTol;
            end
            switch ref.t
                case 'b'
                    if ~strcmp(got.t, 'b') || got.g ~= ref.g
                        ok = false;
                        why = sprintf('expected grade-%d blade, got %s', ref.g, GrassmannSubspaceTest.describe(got));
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
                        if isempty(ref.v) && isfield(got, 'items') && isempty(got.items)
                            return;
                        end
                        ok = false;
                        why = sprintf('expected a number, got %s', GrassmannSubspaceTest.describe(got));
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
                    inf_r = isinf(rv);
                    if ~isequal(inf_r, isinf(gv)) || ~isequal(rv(inf_r), gv(inf_r))
                        ok = false;
                        why = 'Inf pattern differs';
                        return;
                    end
                    rv(inf_r) = 0;
                    gv(inf_r) = 0;
                    tol = rtol * max(1, max(abs(rv(:))));
                    err = max(abs(gv(:) - rv(:)));
                    if ~(err <= tol)
                        ok = false;
                        why = sprintf('values differ by %.3g (tol %.3g)', err, tol);
                    end
                case 's'
                    if ~strcmp(got.t, 's') || ~strcmp(got.v, ref.v)
                        ok = false;
                        why = sprintf('text ''%s'' instead of ''%s''', GrassmannSubspaceTest.describe(got), ref.v);
                    end
                case {'t', 'l'}
                    items = ref.items;
                    if ~iscell(items)
                        items = num2cell(items);
                    end
                    if ~isfield(got, 'items') || numel(got.items) ~= numel(items)
                        ok = false;
                        why = sprintf('expected %d items, got %s', numel(items), GrassmannSubspaceTest.describe(got));
                        return;
                    end
                    for i = 1:numel(items)
                        [ok, why] = GrassmannSubspaceTest.compare(items{i}, got.items{i}, mode);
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
                    s = ['error ' e.v];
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
