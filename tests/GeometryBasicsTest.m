classdef GeometryBasicsTest < matlab.unittest.TestCase
    %GEOMETRYBASICSTEST nuga.geometry (vectors, enums, components, affine, PGA, Witt CGA) against NuGApy.
    %   The data (tests/data_geometry_basics.mat) comes from
    %   tools/reference/gen_geometry_basics.py. Each case holds an environment (a space and
    %   numeric data) and a table of operations replayed in order; a row can store its result
    %   under a name for later rows (encoded blades, decoded components, similitudes, ...).
    %   Cases: misc (module functions of geometry/_vectors.py, PolarAngle, DualQuaternion, the
    %   inverse normal CDF and the Halton helpers of cga_components.py), pga2/pga3
    %   (PGaGeometricSpace), aff3/aff4 (AffineSubspace), witt2/witt3/witt4
    %   (WittCGaGeometricSpace: encoders, classification, decoders, components, versors,
    %   private layout hooks) and can3 (CanonicalCGaBladeComponents through the canonical CGA
    %   space). Blades are compared through their Pluecker coordinates, similitudes through
    %   their similarity matrix, numbers to ~1e-12 relative (1e-8 for rows marked 'l'), text
    %   exactly, errors by their Python exception class and message. A case whose classes are
    %   not available yet is skipped (assumption failure), not failed.

    properties
        R
    end

    properties (TestParameter)
        CaseName = {'misc', 'pga2', 'pga3', 'aff3', 'aff4', 'witt2', 'witt3', 'witt4', 'can3'}
    end

    properties (Constant)
        RelTol = 1e-12     % default relative tolerance
        LooseTol = 1e-8    % rows marked 'l' (decoders that divide by small weights)
    end

    methods (TestClassSetup)
        function loadData(tc)
            here = fileparts(mfilename('fullpath'));
            addpath(fileparts(here));
            tc.R = load(fullfile(here, 'data_geometry_basics.mat'));
        end
    end

    methods (Test)
        function referenceTable(tc, CaseName)
            c = tc.R.(CaseName);
            space = GeometryBasicsTest.makeSpace(tc, c);
            env = c.data;
            if isempty(env)
                env = struct();
            end
            env.SPACE = space;
            ops = c.ops;
            res = c.res;
            failures = {};
            worst = 0;
            for row = 1:size(ops, 1)
                op = ops(row, :);
                nout = str2double(op{11});
                mode = op{12};
                got = cell(1, nout);
                try
                    got = GeometryBasicsTest.runOp(env, op, nout);
                    if strcmp(mode, 'k')
                        e = struct('t', 'k');
                    else
                        e = GeometryBasicsTest.encode(got, nout);
                    end
                catch ME
                    e = struct('t', 'e', 'v', GeometryBasicsTest.errorName(ME), 'msg', ME.message);
                end
                if ~isempty(op{1}) && ~strcmp(e.t, 'e')
                    env.(op{1}) = got{1};
                end
                if strcmp(mode, 'k')
                    if strcmp(e.t, 'e')
                        failures{end + 1} = sprintf('row %d %s(%s): building %s failed: %s', row, op{3}, op{4}, op{1}, e.msg); %#ok<AGROW>
                    end
                    continue;
                end
                [ok, why, err] = GeometryBasicsTest.compare(res{row}, e, mode);
                if ok && ~strcmp(mode, 'l')
                    worst = max(worst, err);
                end
                if ~ok
                    failures{end + 1} = sprintf('row %d %s(%s; %s): %s', row, op{3}, op{4}, ...
                        strjoin(op(5:10), ','), why); %#ok<AGROW>
                end
            end
            fprintf('%s: %d operations, %d differ, worst relative error %.3g\n', CaseName, size(ops, 1), ...
                numel(failures), worst);
            tc.verifyEmpty(failures, sprintf('%s: %d of %d operations differ:\n%s', CaseName, numel(failures), ...
                size(ops, 1), strjoin(failures(1:min(end, 80)), newline)));
        end

        function enums(tc)
            tc.verifyEqual(double(nuga.geometry.CGaBladeEncoding.OPNS_OR_IPNS), 0);
            tc.verifyEqual(double(nuga.geometry.CGaBladeEncoding.VGA), 1);
            tc.verifyEqual(double(nuga.geometry.CGaBladeEncoding.HGA), 2);
            tc.verifyEqual(double(nuga.geometry.CGaBladeEncoding.PGA), 3);
            tc.verifyEqual(double(nuga.geometry.CGaBladeEncoding.OPNS), 4);
            tc.verifyEqual(double(nuga.geometry.CGaBladeEncoding.IPNS), 5);
            tc.verifyEqual(cellstr(enumeration('nuga.geometry.CGaBladeKind')).', ...
                {'UNDEFINED', 'DIRECTION', 'TANGENT', 'FLAT', 'ROUND'});
            tc.verifyEqual(double(enumeration('nuga.geometry.CGaBladeKind')).', 0:4);
            tc.verifyEqual(char(nuga.geometry.CGaBladeKind.FLAT), 'FLAT');
        end

        function valueTypes(tc)
            v = nuga.geometry.Vectors.vec([1 2 3]);
            tc.verifySize(v, [3 1]);
            tc.verifyError(@() nuga.geometry.Vectors.vec([1 2], 3), 'nuga:ValueError');
            a = nuga.geometry.PolarAngle(0.25);
            tc.verifyTrue(nuga.geometry.Vectors.angle(a) == a);
            tc.verifyFalse(a == nuga.geometry.PolarAngle(0.5));
            tc.verifyEqual(nuga.geometry.Vectors.angle(0.25).RadiansValue, 0.25);
            dq = nuga.geometry.DualQuaternion.fromRotationTranslation([0 0 0 2], [1 2 3]);
            tc.verifyEqual(dq.getTranslation(), [1; 2; 3], 'AbsTol', 1e-14);
            tc.verifyEqual(dq.getRotation(), [0; 0; 0; 1]);
            tc.verifyError(@() nuga.geometry.CGaBladeComponents.normalInvCdf(0), 'nuga:StatisticsError');
            tc.verifyEqual(nuga.geometry.CGaBladeComponents.normalInvCdf(0.5), 0);
        end

        function pgaObjects(tc)
            pga = nuga.geometry.PGaGeometricSpace.create(3);
            tc.verifyClass(pga, 'nuga.geometry.PGaGeometricSpace');
            tc.verifyTrue(pga.GalileanSpaceBase.IsGalilean);
            tc.verifyEqual(pga.Dim, 4);
            tc.verifyEqual(pga.Tolerances, pga.GalileanSpaceBase.Tolerances);
            m = pga.translation([1 2 3]);
            tc.verifyClass(m, 'nuga.CanonicalSimilitude');
            % the motor moves the PGA point (1, 1, 1) to (2, 3, 4)
            moved = m.mapSubspace(pga.point([1 1 1]));
            tc.verifyTrue(moved.isSameSpan(pga.point([2 3 4])));
            [d, u, v] = nuga.geometry.PGaGeometricSpace.axisFrame3d([0 0 0], 1e-12);
            tc.verifyEmpty(d);
            tc.verifyEmpty(u);
            tc.verifyEmpty(v);
        end

        function affineObjects(tc)
            e = nuga.EuclideanQuadraticSpace.euclidean(3);
            a = nuga.geometry.AffineSubspace([1 2 3], e.vector([1 0 0]));
            b = nuga.geometry.AffineSubspace([0 0 3], e.vector([0 1 0]));
            c = a.intersection(b);
            tc.verifyClass(c, 'nuga.geometry.AffineSubspace');
            tc.verifyEqual(c.Origin, [0; 2; 3], 'AbsTol', 1e-14);
            tc.verifyEqual(c.SubspaceDimension, 0);
            far = nuga.geometry.AffineSubspace([0 0 5], e.vector([0 1 0]));
            tc.verifyEmpty(a.intersection(far));
            tc.verifyEqual(a.toString(), 'AffineSubspace(origin=[1.0, 2.0, 3.0], dim=1)');
            tc.verifyTrue(a.contains([5 2 3]));
            tc.verifyFalse(a.contains([5 2 4]));
        end

        function componentsClasses(tc)
            tc.assumeTrue(exist('nuga.geometry.WittCGaGeometricSpace', 'class') == 8, ...
                'nuga.geometry.WittCGaGeometricSpace is not available');
            cga = nuga.geometry.WittCGaGeometricSpace.create(3);
            e = cga.EuclideanSpaceBase;
            c = nuga.geometry.WittCGaBladeComponents.roundFromAttitude(cga, e.vector([1 0 0]), [1 2 3], 4);
            tc.verifyClass(c, 'nuga.geometry.WittCGaBladeComponents');
            tc.verifyClass(c.normalize(), 'nuga.geometry.WittCGaBladeComponents');
            tc.verifyClass(nuga.geometry.CanonicalCGaBladeComponents.flatFromNormal(cga, e.vector([1 0 0]), [0 0 0]), ...
                'nuga.geometry.CanonicalCGaBladeComponents');
            [p, q] = c.getPointPairEndpoints();
            tc.verifyEqual([p, q], [3 -1; 2 2; 3 3], 'AbsTol', 1e-14);
            d = cga.decodeOpnsRound(cga.opnsRound([1 2 3], e.vector([1 0 0]), 4));
            tc.verifyClass(d, 'nuga.geometry.WittCGaBladeComponents');
            tc.verifyEqual(d.Center, [1; 2; 3], 'AbsTol', 1e-12);
            tc.verifyEqual(d.SquaredRadius, 4, 'AbsTol', 1e-12);
            tc.verifyEqual(c.repr(), 'WittCGaBladeComponents(kind=ROUND, center=[1.0, 2.0, 3.0], squared_radius=4.0)');
        end
    end

    % =====================================================================
    methods (Static)
        function space = makeSpace(tc, c)
            kind = char(c.kind);
            n = double(c.params(1));
            switch kind
                case 'none'
                    space = [];
                case 'pga'
                    space = nuga.geometry.PGaGeometricSpace.create(n);
                case 'euclidean'
                    space = nuga.EuclideanQuadraticSpace.euclidean(n);
                case 'witt'
                    tc.assumeTrue(exist('nuga.geometry.WittCGaGeometricSpace', 'class') == 8, ...
                        'nuga.geometry.WittCGaGeometricSpace is not available');
                    space = nuga.geometry.WittCGaGeometricSpace.create(n);
                case 'canonical'
                    tc.assumeTrue(exist('nuga.geometry.CanonicalCGaGeometricSpace', 'class') == 8, ...
                        'nuga.geometry.CanonicalCGaGeometricSpace is not available');
                    space = nuga.geometry.CanonicalCGaGeometricSpace.create(n);
            end
        end

        function v = resolve(env, a)
            switch a(1)
                case '~'
                    v = [];
                case '!'
                    v = a(2) == 'T';
                case {'#', '%'}
                    v = str2double(a(2:end));
                case '&'
                    v = nuga.geometry.CGaBladeKind.(a(2:end));
                case '['
                    parts = strsplit(a(2:end - 1), ',');
                    parts = parts(~cellfun(@isempty, parts));
                    v = cellfun(@(p) env.(p), parts, 'UniformOutput', false);
                otherwise
                    v = env.(a);
            end
        end

        function out = runOp(env, op, nout)
            vals = {};
            for i = 5:10
                a = op{i};
                if isempty(a)
                    continue;
                end
                if startsWith(a, '*[')
                    vals = [vals, GeometryBasicsTest.resolve(env, a(2:end))]; %#ok<AGROW>
                else
                    vals{end + 1} = GeometryBasicsTest.resolve(env, a); %#ok<AGROW>
                end
            end
            if ~isempty(op{4})
                obj = env.(op{4});
            end
            mop = op{3};
            kind = mop(1);
            name = mop(3:end);
            out = cell(1, nout);
            switch kind
                case 'm'
                    [out{:}] = obj.(name)(vals{:});
                case 'p'
                    out{1} = obj.(name);
                case {'f', 'c'}
                    [out{:}] = feval(name, vals{:});
                case 'x'
                    switch name
                        case 'invCdf'
                            out{1} = arrayfun(@nuga.geometry.CGaBladeComponents.normalInvCdf, vals{1});
                        case 'fillQuasi'
                            out{1} = nuga.geometry.CGaBladeComponents.fillQuasiUniformSpherePoint(zeros(vals{1}, 1), vals{2} + 1);
                        case 'axisFrame'
                            [out{:}] = nuga.geometry.PGaGeometricSpace.axisFrame3d(vals{:});
                    end
            end
        end

        function e = encode(out, nout)
            if nout == 1
                e = GeometryBasicsTest.encodeValue(out{1});
            else
                items = cell(nout, 1);
                for i = 1:nout
                    items{i} = GeometryBasicsTest.encodeValue(out{i});
                end
                e = struct('t', 't', 'items', {items});
            end
        end

        function e = encodeValue(x)
            if isa(x, 'nuga.GrassmannSubspace')
                e = struct('t', 'b', 'g', x.SubspaceDimensions, 'pl', x.Weight * GeometryBasicsTest.minors(x.BasisMatrix));
            elseif isa(x, 'nuga.GrassmannSimilitude')
                e = struct('t', 'n', 'v', x.getSimilarityMatrix());
            elseif isa(x, 'nuga.geometry.CGaBladeComponents')
                parts = strsplit(class(x), '.');
                e = struct('t', 'c', 'cls', parts{end}, 'kind', double(x.Kind), 'center', x.Center, ...
                    'sq', x.SquaredRadius, 'isatt', double(x.IsAttitude), ...
                    'sub', GeometryBasicsTest.encodeValue(x.SubspaceBase), ...
                    'att', GeometryBasicsTest.encodeValue(x.getVgaAttitude()));
            elseif isa(x, 'nuga.geometry.AffineSubspace')
                e = struct('t', 'a', 'origin', x.Origin, 'lin', GeometryBasicsTest.encodeValue(x.LinearSubspaceBase));
            elseif isa(x, 'nuga.geometry.PolarAngle')
                e = struct('t', 'n', 'v', x.RadiansValue);
            elseif isa(x, 'nuga.geometry.DualQuaternion')
                e = struct('t', 't', 'items', {{struct('t', 'n', 'v', x.Real); struct('t', 'n', 'v', x.Dual)}});
            elseif isa(x, 'nuga.geometry.CGaBladeKind')
                e = struct('t', 'n', 'v', double(x));
            elseif isstruct(x) && isscalar(x)
                % Python NamedTuple (CenterAndSquaredRadius, WeightAndCenter): fields in tuple order
                items = cellfun(@GeometryBasicsTest.encodeValue, struct2cell(x), 'UniformOutput', false);
                e = struct('t', 't', 'items', {items});
            elseif iscell(x)
                items = cellfun(@GeometryBasicsTest.encodeValue, x(:), 'UniformOutput', false);
                e = struct('t', 'l', 'items', {items});
            elseif ischar(x) || isstring(x)
                e = struct('t', 's', 'v', char(x));
            elseif (isnumeric(x) || islogical(x)) && isequal(size(x), [0 0])
                e = struct('t', 'z');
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

        function [ok, why, err] = compare(ref, got, mode)
            %COMPARE Reference encoding against the MATLAB encoding; err is the relative error of numbers.
            ok = true;
            why = '';
            err = 0;
            if strcmp(ref.t, 'e')
                if ~strcmp(got.t, 'e') || ~strcmp(got.v, ref.v)
                    ok = false;
                    why = sprintf('expected %s error (%s), got %s', ref.v, ref.msg, GeometryBasicsTest.describe(got));
                elseif ~strcmp(strtrim(char(got.msg)), strtrim(char(ref.msg)))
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
                rtol = GeometryBasicsTest.LooseTol;
            else
                rtol = GeometryBasicsTest.RelTol;
            end
            switch ref.t
                case 'z'
                    isNone = strcmp(got.t, 'z');
                    if strcmp(got.t, 't')
                        isNone = all(cellfun(@(g) strcmp(g.t, 'z'), got.items));
                    end
                    if ~isNone
                        ok = false;
                        why = sprintf('expected None, got %s', GeometryBasicsTest.describe(got));
                    end
                case 'b'
                    if ~strcmp(got.t, 'b') || got.g ~= ref.g
                        ok = false;
                        why = sprintf('expected grade-%d blade, got %s', ref.g, GeometryBasicsTest.describe(got));
                        return;
                    end
                    [ok, why, err] = GeometryBasicsTest.compareNumbers(ref.pl, got.pl, rtol, strcmp(mode, 'u'));
                    if ~ok
                        why = ['Pluecker coordinates: ' why];
                    end
                case {'n', 'x'}
                    if ~strcmp(got.t, 'n')
                        ok = false;
                        why = sprintf('expected a number, got %s', GeometryBasicsTest.describe(got));
                        return;
                    end
                    if strcmp(ref.t, 'x')
                        rv = double(ref.v);
                        gv = double(got.v);
                        if ~isequal(rv(:), gv(:))
                            ok = false;
                            why = sprintf('expected %s, got %s', mat2str(rv), mat2str(gv));
                        end
                        return;
                    end
                    [ok, why, err] = GeometryBasicsTest.compareNumbers(ref.v, got.v, rtol, false);
                case 's'
                    if ~strcmp(got.t, 's')
                        ok = false;
                        why = sprintf('expected text ''%s'', got %s', ref.v, GeometryBasicsTest.describe(got));
                    elseif ~strcmp(got.v, ref.v)
                        % text holding computed floats: the same words, numbers within the tolerance
                        [ok, err] = GeometryBasicsTest.textClose(char(ref.v), char(got.v), rtol);
                        if ~ok
                            why = sprintf('text ''%s'' instead of ''%s''', got.v, ref.v);
                        end
                    end
                case 'c'
                    if ~strcmp(got.t, 'c')
                        ok = false;
                        why = sprintf('expected components, got %s', GeometryBasicsTest.describe(got));
                        return;
                    end
                    if ~strcmp(got.cls, ref.cls) || got.kind ~= ref.kind || got.isatt ~= ref.isatt
                        ok = false;
                        why = sprintf('components %s kind %d isatt %d instead of %s kind %d isatt %d', got.cls, ...
                            got.kind, got.isatt, ref.cls, ref.kind, ref.isatt);
                        return;
                    end
                    [ok, why, e1] = GeometryBasicsTest.compareNumbers(ref.center, got.center, rtol, false);
                    if ~ok, why = ['center: ' why]; return; end
                    [ok, why, e2] = GeometryBasicsTest.compareNumbers(ref.sq, got.sq, rtol, false);
                    if ~ok, why = ['squared radius: ' why]; return; end
                    [ok, why, e3] = GeometryBasicsTest.compare(ref.sub, got.sub, mode);
                    if ~ok, why = ['subspace: ' why]; return; end
                    [ok, why, e4] = GeometryBasicsTest.compare(ref.att, got.att, mode);
                    if ~ok, why = ['attitude: ' why]; return; end
                    err = max([e1, e2, e3, e4]);
                case 'a'
                    if ~strcmp(got.t, 'a')
                        ok = false;
                        why = sprintf('expected an affine subspace, got %s', GeometryBasicsTest.describe(got));
                        return;
                    end
                    [ok, why, e1] = GeometryBasicsTest.compareNumbers(ref.origin, got.origin, rtol, false);
                    if ~ok, why = ['origin: ' why]; return; end
                    [ok, why, e2] = GeometryBasicsTest.compare(ref.lin, got.lin, mode);
                    if ~ok, why = ['linear part: ' why]; return; end
                    err = max(e1, e2);
                case {'t', 'l'}
                    items = ref.items;
                    if ~iscell(items)
                        items = num2cell(items);
                    end
                    if ~isfield(got, 'items') || numel(got.items) ~= numel(items)
                        ok = false;
                        why = sprintf('expected %d items, got %s', numel(items), GeometryBasicsTest.describe(got));
                        return;
                    end
                    for i = 1:numel(items)
                        [ok, why, ei] = GeometryBasicsTest.compare(items{i}, got.items{i}, mode);
                        err = max(err, ei);
                        if ~ok
                            why = sprintf('item %d: %s', i, why);
                            return;
                        end
                    end
            end
        end

        function [ok, why, err] = compareNumbers(rv, gv, rtol, upToSign)
            ok = true;
            why = '';
            err = 0;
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
            infR = isinf(rv);
            if ~isequal(infR, isinf(gv)) || ~isequal(rv(infR), gv(infR))
                ok = false;
                why = 'Inf pattern differs';
                return;
            end
            rv(infR) = 0;
            gv(infR) = 0;
            scale = max(1, max(abs(rv(:))));
            d = max(abs(gv(:) - rv(:)));
            if upToSign
                d = min(d, max(abs(gv(:) + rv(:))));
            end
            err = d / scale;
            if ~(err <= rtol)
                ok = false;
                why = sprintf('values differ by %.3g relative (tol %.3g): %s vs %s', err, rtol, ...
                    mat2str(gv(:).', 6), mat2str(rv(:).', 6));
            end
        end

        function [ok, err] = textClose(r, g, rtol)
            %TEXTCLOSE Same text apart from numbers, which agree to rtol relative (or, for numbers
            %   printed with at most 6 significant digits in both, to one unit of the last digit).
            pat = '[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?';
            [rn, rs] = regexp(r, pat, 'match', 'split');
            [gn, gs] = regexp(g, pat, 'match', 'split');
            err = 0;
            ok = numel(rn) == numel(gn) && isequal(rs, gs);
            if ~ok
                return;
            end
            for i = 1:numel(rn)
                a = str2double(rn{i});
                b = str2double(gn{i});
                d = abs(a - b);
                rel = d / max(1, abs(a));
                if rel <= rtol
                    err = max(err, rel);
                    continue;
                end
                mant = regexprep(rn{i}, '[eE].*$', '');
                digits = regexprep(regexprep(mant, '[^0-9]', ''), '^0+', '');
                dot = strfind(mant, '.');
                if isempty(dot)
                    decimals = 0;
                else
                    decimals = numel(mant) - dot;
                end
                ex = regexp(rn{i}, '[eE]([-+]?\d+)$', 'tokens', 'once');
                if isempty(ex)
                    ex = 0;
                else
                    ex = str2double(ex{1});
                end
                unit = 10 ^ (ex - decimals);
                if numel(rn{i}) == numel(gn{i}) && numel(digits) <= 6 && d <= unit * (1 + 1e-9)
                    continue;
                end
                ok = false;
                return;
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
                case 'z'
                    s = 'None';
                otherwise
                    s = e.t;
            end
        end
    end
end
