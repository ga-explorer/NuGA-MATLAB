classdef CanonicalCGaTest < matlab.unittest.TestCase
    %CANONICALCGATEST nuga.geometry.CanonicalCGaGeometricSpace against NuGApy reference data.
    %   The data (tests/data_canonical_cga.mat) comes from tools/reference/gen_canonical_cga.py:
    %   for base Euclidean dimensions n = 2, 3, 4 it holds explicit inputs (points, normals,
    %   rotation matrices, Euclidean attitudes of every grade as an orthonormal basis and a
    %   weight, Euclidean similitudes) and a table of about 5000 operations per case run in
    %   order: encoders of points, spheres, planes, flats, directions, tangents and rounds
    %   (OPNS and IPNS, every attitude grade, from points), the classification and every
    %   decoder of each encoded blade (kind, components, attitudes, normals, weights, centres,
    %   radii, normalization, conversions between kinds, distances and containment), versors
    %   (translation, transversion, scaling, dilation, rotations, reflections, motors,
    %   loxodromic and circular maps, PGA aliases) with their action on blades, and invalid
    %   inputs. Blades are compared through their Pluecker coordinates (weight times the
    %   k x k minors of the basis), versors through their similarity matrix and reflection
    %   count, blade components through kind, centre, squared radius and attitude, numbers
    %   to ~1e-12 relative, text exactly, errors by their Python exception class
    %   (nuga:<Class>) and message.

    properties
        R
    end

    properties (TestParameter)
        CaseName = {'n2', 'n3', 'n4'}
    end

    properties (Constant)
        RelTol = 1e-12        % default relative tolerance
        LooseTol = 1e-9       % mode 'l'
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.R = load(fullfile(here, 'data_canonical_cga.mat'));
        end
    end

    methods (Test)
        function referenceTable(tc, CaseName)
            c = tc.R.(CaseName);
            env = CanonicalCGaTest.makeEnv(c);
            failures = {};
            worst = 0;
            worstOp = '';
            nRows = size(c.ops, 1);
            for row = 1:nRows
                op = c.ops(row, :);
                target = op{1};
                args = op{4};
                if isempty(args)
                    args = {};
                else
                    args = strsplit(args, '|');
                end
                nout = str2double(op{5});
                mode = op{6};
                try
                    got = CanonicalCGaTest.runOp(env, op{2}, op{3}, args, nout);
                    if ~isempty(target)
                        env.(target) = got{1};
                    end
                    enc = CanonicalCGaTest.encode(got, nout);
                catch ME
                    enc = struct('t', 'e', 'v', CanonicalCGaTest.errorName(ME), 'msg', ME.message);
                end
                [ok, why, rel] = CanonicalCGaTest.compare(c.res{row}, enc, mode);
                if rel > worst
                    worst = rel;
                    worstOp = sprintf('%s(%s; %s)', op{2}, op{3}, op{4});
                end
                if ~ok
                    failures{end + 1} = sprintf('%s row %d: %s(%s; %s): %s', CaseName, row, op{2}, op{3}, op{4}, why); %#ok<AGROW>
                end
            end
            tc.log(matlab.unittest.Verbosity.Terse, sprintf('%s: %d operations, worst relative difference %.3g (%s)', ...
                CaseName, nRows, worst, worstOp));
            tc.verifyEmpty(failures, sprintf('%s: %d of %d operations differ:\n%s', CaseName, numel(failures), ...
                nRows, strjoin(failures(1:min(end, 60)), newline)));
        end

        function namedTupleStructs(tc)
            % NamedTuples CenterAndSquaredRadius / WeightAndCenter are structs with fixed field names.
            g = nuga.geometry.CanonicalCGaGeometricSpace.create(3);
            s = g.ipnsHyperSphere([1; 2; 3], 4.0, 2.0);
            cs = g.decodeIpnsHyperSphereCenterAndSquaredRadius(s);
            tc.verifyEqual(fieldnames(cs), {'Center'; 'SquaredRadius'});
            tc.verifyEqual(cs.Center, [1; 2; 3], 'AbsTol', 1e-14);
            tc.verifyEqual(cs.SquaredRadius, 4.0, 'AbsTol', 1e-13);
            wc = g.decodeIpnsHyperSphereWeightAndCenter(s);
            tc.verifyEqual(fieldnames(wc), {'Weight'; 'Center'});
            tc.verifyEqual(wc.Weight, 2.0, 'AbsTol', 1e-14);
            r = g.decodeOpnsRoundCenterAndSquaredRadius(s.gaDual());
            tc.verifyEqual(fieldnames(r), {'Center'; 'SquaredRadius'});
            tc.verifyEqual(r.Center, [1; 2; 3], 'AbsTol', 1e-12);
        end

        function classAndHooks(tc)
            % Construction, the core class, the components class and the repr.
            g = nuga.geometry.CanonicalCGaGeometricSpace.create(nuga.EuclideanQuadraticSpace.euclidean(2));
            tc.verifyClass(g, 'nuga.geometry.CanonicalCGaGeometricSpace');
            tc.verifyTrue(isa(g, 'nuga.geometry.CGaGeometricSpaceCore'));
            tc.verifyEqual(g.toString(), 'CanonicalCGaGeometricSpace(n=2)');
            tc.verifyEqual(g.componentsType(), 'nuga.geometry.CanonicalCGaBladeComponents');
            tc.verifyClass(g.decodeOpnsBlade(g.opnsFlat([1; 2], g.EuclideanSpaceBase.vector([1; 0]))), ...
                'nuga.geometry.CanonicalCGaBladeComponents');
            tc.verifyClass(g.translation([1; 2]), 'nuga.CanonicalSimilitude');
            tc.verifyEqual(g.Tolerances, g.MinkowskiSpaceBase.Tolerances);
            tc.verifyError(@() nuga.geometry.CanonicalCGaGeometricSpace.create(), 'nuga:AttributeError');
            % the core has a zero-argument constructor path for subclasses
            core = nuga.geometry.CGaGeometricSpaceCore();
            tc.verifyEmpty(core.MinkowskiSpaceBase);
            % writers return the updated matrix
            m = g.writeTranslationPair(zeros(4, 2), 1, 4, [1; 0], 2.0);
            tc.verifyEqual(m, [1 1; 0 0; 0 -1; 0 -1]);
        end
    end

    % =====================================================================
    methods (Static)
        function env = makeEnv(c)
            env = struct();
            n = double(c.n);
            names = fieldnames(c.data);
            for i = 1:numel(names)
                env.(names{i}) = c.data.(names{i});
            end
            if isempty(env.simN0)
                env.simN0 = zeros(n, 0);
            end
            e = nuga.EuclideanQuadraticSpace.euclidean(n);
            names = fieldnames(c.blades);
            for i = 1:numel(names)
                b = c.blades.(names{i});
                q = b.Q;
                if isempty(q)
                    q = zeros(n, 0);
                end
                env.(names{i}) = e.subspace(q, b.w, true);
            end
            env.E = e;
            env.M = nuga.CanonicalQuadraticSpace.minkowski(n + 2);
            env.Ebig = nuga.EuclideanQuadraticSpace.euclidean(n + 1);
            env.Mbad = nuga.CanonicalQuadraticSpace.euclidean(n + 2);
            env.G = nuga.geometry.CanonicalCGaGeometricSpace.create(n);
            env.Esmall = nuga.EuclideanQuadraticSpace.euclidean(n - 1);
        end

        function v = resolve(env, a)
            if strcmp(a, '~')
                v = [];
            elseif strcmp(a, '!T')
                v = true;
            elseif strcmp(a, '!F')
                v = false;
            elseif a(1) == '#'
                v = str2double(a(2:end));
            else
                v = env.(a);
            end
        end

        function out = runOp(env, op, selfName, args, nout)
            vals = cellfun(@(a) CanonicalCGaTest.resolve(env, a), args, 'UniformOutput', false);
            out = cell(1, nout);
            switch op
                case 'create'
                    out{1} = nuga.geometry.CanonicalCGaGeometricSpace.create(vals{:});
                case 'ctor'
                    out{1} = nuga.geometry.CanonicalCGaGeometricSpace(vals{:});
                case 'dq'
                    out{1} = nuga.geometry.DualQuaternion.fromRotationTranslation(vals{:});
                case 'esim'
                    out{1} = env.E.similitude(vals{:});
                otherwise
                    obj = env.(selfName);
                    if op(1) == '.'
                        out{1} = obj.(op(2:end));
                    elseif strcmp(op, 'toString')
                        out{1} = obj.toString();
                    else
                        [out{:}] = obj.(op)(vals{:});
                    end
            end
        end

        function e = encode(out, nout)
            if nout == 1
                e = CanonicalCGaTest.encodeValue(out{1});
            else
                items = cell(nout, 1);
                for i = 1:nout
                    items{i} = CanonicalCGaTest.encodeValue(out{i});
                end
                e = struct('t', 't', 'items', {items});
            end
        end

        function e = encodeValue(x)
            if isa(x, 'nuga.GrassmannSubspace')
                e = struct('t', 'b', 'g', x.SubspaceDimensions, 'pl', x.Weight * CanonicalCGaTest.minors(x.BasisMatrix));
            elseif isa(x, 'nuga.GrassmannSimilitude')
                e = struct('t', 'm', 'v', x.getSimilarityMatrix(), 'c', x.Count);
            elseif isa(x, 'nuga.geometry.CGaBladeComponents')
                e = struct('t', 'c', 'k', char(x.Kind), 'ctr', x.Center, 'r2', x.SquaredRadius, ...
                    'att', CanonicalCGaTest.encodeValue(x.getVgaAttitude()));
            elseif isa(x, 'nuga.geometry.CGaGeometricSpaceCore')
                e = struct('t', 's', 'v', x.toString());
            elseif isa(x, 'nuga.geometry.DualQuaternion')
                e = struct('t', 'n', 'v', [x.Real(:); x.Dual(:)]);
            elseif isa(x, 'nuga.geometry.CGaBladeKind')
                e = struct('t', 's', 'v', char(x));
            elseif isstruct(x)
                items = cellfun(@CanonicalCGaTest.encodeValue, struct2cell(x), 'UniformOutput', false);
                e = struct('t', 't', 'items', {items});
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

        function [ok, why, rel] = compare(ref, got, mode)
            %COMPARE ok, reason and the relative difference (0 for exact kinds).
            ok = true;
            why = '';
            rel = 0;
            if strcmp(ref.t, 'e')
                if ~strcmp(got.t, 'e') || ~strcmp(got.v, ref.v)
                    ok = false;
                    why = sprintf('expected %s error (%s), got %s', ref.v, ref.msg, CanonicalCGaTest.describe(got));
                elseif ~strcmp(mode, 'e') && ~strcmp(strtrim(char(got.msg)), strtrim(char(ref.msg)))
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
                rtol = CanonicalCGaTest.LooseTol;
            else
                rtol = CanonicalCGaTest.RelTol;
            end
            switch ref.t
                case 'b'
                    if ~strcmp(got.t, 'b') || got.g ~= ref.g
                        ok = false;
                        why = sprintf('expected grade-%d blade, got %s', ref.g, CanonicalCGaTest.describe(got));
                        return;
                    end
                    [ok, why, rel] = CanonicalCGaTest.compareNumbers(ref.pl, got.pl, rtol, 'Pluecker coordinates');
                case 'm'
                    if ~strcmp(got.t, 'm') || got.c ~= ref.c
                        ok = false;
                        why = sprintf('expected a similitude with %d reflections, got %s', ref.c, CanonicalCGaTest.describe(got));
                        return;
                    end
                    [ok, why, rel] = CanonicalCGaTest.compareNumbers(ref.v, got.v, rtol, 'similarity matrix');
                case 'c'
                    if ~strcmp(got.t, 'c') || ~strcmp(got.k, ref.k)
                        ok = false;
                        why = sprintf('expected %s components, got %s', ref.k, CanonicalCGaTest.describe(got));
                        return;
                    end
                    [ok, why, rel] = CanonicalCGaTest.compareNumbers(ref.ctr, got.ctr, rtol, 'centre');
                    if ~ok
                        return;
                    end
                    rel2 = 0;
                    if min(abs([ref.r2(:); got.r2(:)])) < 1e25    % a larger one is a flat up to rounding, and random
                        [ok, why, rel2] = CanonicalCGaTest.compareNumbers(ref.r2, got.r2, rtol, 'squared radius');
                    end
                    rel = max(rel, rel2);
                    if ~ok
                        return;
                    end
                    [ok, why, rel3] = CanonicalCGaTest.compare(ref.att, got.att, mode);
                    rel = max(rel, rel3);
                    if ~ok
                        why = ['attitude: ' why];
                    end
                case {'n', 'x'}
                    if ~strcmp(got.t, 'n')
                        ok = false;
                        why = sprintf('expected a number, got %s', CanonicalCGaTest.describe(got));
                        return;
                    end
                    if strcmp(ref.t, 'x')
                        if ~isequal(double(ref.v), double(got.v))
                            ok = false;
                            why = sprintf('expected %s, got %s', mat2str(double(ref.v)), mat2str(double(got.v)));
                        end
                        return;
                    end
                    [ok, why, rel] = CanonicalCGaTest.compareNumbers(ref.v, got.v, rtol, 'values');
                case 's'
                    if ~strcmp(got.t, 's') || ~strcmp(got.v, ref.v)
                        ok = false;
                        why = sprintf('text ''%s'' instead of ''%s''', CanonicalCGaTest.describe(got), ref.v);
                    end
                case {'t', 'l'}
                    items = ref.items;
                    if ~iscell(items)
                        items = num2cell(items);
                    end
                    if ~isfield(got, 'items') || numel(got.items) ~= numel(items)
                        ok = false;
                        why = sprintf('expected %d items, got %s', numel(items), CanonicalCGaTest.describe(got));
                        return;
                    end
                    for i = 1:numel(items)
                        [ok, why, r] = CanonicalCGaTest.compare(items{i}, got.items{i}, mode);
                        rel = max(rel, r);
                        if ~ok
                            why = sprintf('item %d: %s', i, why);
                            return;
                        end
                    end
            end
        end

        function [ok, why, rel] = compareNumbers(rv, gv, rtol, what)
            ok = true;
            why = '';
            rel = 0;
            rv = double(rv);
            gv = double(gv);
            if isempty(rv) && isempty(gv)
                return;
            end
            if isvector(rv) && isvector(gv) && numel(rv) == numel(gv)
                rv = rv(:);
                gv = gv(:);
            end
            if ~isequal(size(rv), size(gv))
                ok = false;
                why = sprintf('%s: size %s instead of %s', what, mat2str(size(gv)), mat2str(size(rv)));
                return;
            end
            if ~isequal(isnan(rv), isnan(gv))
                ok = false;
                why = sprintf('%s: NaN pattern differs', what);
                return;
            end
            rv(isnan(rv)) = 0;
            gv(isnan(gv)) = 0;
            infR = isinf(rv);
            if ~isequal(infR, isinf(gv)) || ~isequal(rv(infR), gv(infR))
                ok = false;
                why = sprintf('%s: Inf pattern differs', what);
                return;
            end
            rv(infR) = 0;
            gv(infR) = 0;
            if strcmp(what, 'centre') && norm(rv) > 1e13 && norm(gv) > 1e13
                return;     % a flat decoded as a round: its centre is at infinity, up to rounding
            end
            scale = max(1, max(abs(rv(:))));
            err = max(abs(gv(:) - rv(:)));
            rel = err / scale;
            if ~(err <= rtol * scale)
                ok = false;
                why = sprintf('%s differ by %.3g (tol %.3g): %s vs %s', what, err, rtol * scale, ...
                    mat2str(gv(:).', 6), mat2str(rv(:).', 6));
            end
        end

        function s = describe(e)
            switch e.t
                case 'e'
                    s = ['error ' e.v ': ' e.msg];
                case 'b'
                    s = sprintf('grade-%d blade', e.g);
                case 'm'
                    s = sprintf('similitude (%d reflections)', e.c);
                case 'c'
                    s = sprintf('%s components', e.k);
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
