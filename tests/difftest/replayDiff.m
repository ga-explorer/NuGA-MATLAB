function report = replayDiff(jsonFile, varargin)
%REPLAYDIFF Replay a NuGApy differential-test recording in MATLAB and compare the results.
%   report = replayDiff(file) executes every recorded step (tools/difftest/recorder.py) with
%   the MATLAB port, translating names (method snake_case -> lowerCamelCase, property
%   snake_case -> UpperCamelCase, static class -> nuga.<Class>), and compares each result
%   with Python's. Options (name-value): 'Verbose' (false), 'NameMap' (struct of
%   python_name -> MATLAB name overrides).
%
%   report.Rows is a struct array with one element per step: Id, Call, Status, Err, Detail.
%   report.Bad holds the rows of the failing steps, and report.Counts is a struct with the
%   number of steps of each status (dashes written as underscores).
%   Status: ok | mismatch | error-expected (both raised, same type) | error-type
%   (both raised, different type) | missing-error (Python raised, MATLAB did not) |
%   matlab-error (MATLAB raised, Python did not) | skipped (unsupported result type).

p = inputParser;
p.addParameter('Verbose', false);
p.addParameter('NameMap', struct());
p.parse(varargin{:});
opt = p.Results;

data = jsondecode(fileread(jsonFile));
steps = asCell(data.steps);
results = cell(numel(steps), 1);      % MATLAB outputs (cell of outputs per step)
nSteps = numel(steps);
Id = cell(nSteps, 1);
Call = cell(nSteps, 1);
Status = cell(nSteps, 1);
Err = num2cell(nan(nSteps, 1));
Detail = repmat({''}, nSteps, 1);

for k = 1:nSteps
    st = steps{k};
    Id{k} = st.id;
    callText = describe(st);
    Call{k} = callText;
    outs = {};
    merr = [];
    try
        args = decodeArgs(st.args, results);
        nv = asCell(st.namevalue);
        for j = 1:numel(nv)
            args = [args, {nv{j}.name, decodeArg(nv{j}.value, results)}]; %#ok<AGROW>
        end
        nout = st.nout;
        switch st.kind
            case 'static'
                fname = mapName(st.name, 'method', opt.NameMap);
                fh = str2func(['nuga.' st.cls '.' fname]);
                outs = cell(1, nout);
                [outs{:}] = fh(args{:});
            case 'method'
                obj = resolveRef(st.target, results);
                fname = mapName(st.name, 'method', opt.NameMap);
                outs = cell(1, nout);
                if nout == 1 && isResultNone(st)
                    % methods returning None in Python may return nothing in MATLAB
                    try
                        [outs{:}] = obj.(fname)(args{:});
                    catch ME
                        if any(strcmp(ME.identifier, {'MATLAB:TooManyOutputs', 'MATLAB:maxlhs'}))
                            obj.(fname)(args{:});
                            outs = {[]};
                        else
                            rethrow(ME);
                        end
                    end
                else
                    [outs{:}] = obj.(fname)(args{:});
                end
            case 'property'
                obj = resolveRef(st.target, results);
                pname = mapName(st.name, 'property', opt.NameMap);
                outs = {obj.(pname)};
                if nout > 1 && isnumeric(outs{1}) && numel(outs{1}) == nout
                    % tuple-valued property: MATLAB returns a row (PORTING_CONVENTIONS §10)
                    outs = num2cell(outs{1}(:).');
                end
        end
    catch ME
        merr = ME;
    end
    results{k} = outs;

    pyErr = st.error;
    if ~isempty(pyErr)
        if isempty(merr)
            Status{k} = 'missing-error';
            Detail{k} = [char(pyErr.type) ': ' char(pyErr.message)];
        elseif strcmp(merr.identifier, ['nuga:' pyErr.type]) || strcmp(pyErr.type, 'TypeError')
            % a Python TypeError is an argument the recording chose badly: any MATLAB error is fine
            Status{k} = 'error-expected';
        else
            Status{k} = 'error-type';
            Detail{k} = sprintf('python %s / matlab %s: %s', pyErr.type, merr.identifier, merr.message);
        end
        continue;
    end
    if ~isempty(merr)
        Status{k} = 'matlab-error';
        Detail{k} = sprintf('%s: %s', merr.identifier, firstLine(merr));
        continue;
    end
    if isResultNone(st) && contains(st.name, '_in_place')
        % Python mutates and returns None; MATLAB returns the updated array (§3)
        Status{k} = 'ok'; Err{k} = 0;
        continue;
    end
    st.rtol = effectiveRtol(st);
    try
        [handled, ok, worst, msg] = compareSpecial(st, outs, args, results);
        if handled
            % invariant comparison for a result that is not unique
        elseif st.nout > 1
            pyItems = asCell(st.result.tuple);
            worst = 0; ok = true; msg = '';
            for j = 1:numel(pyItems)
                [okj, ej, mj] = compareValue(pyItems{j}, outs{j}, st.rtol);
                worst = max(worst, ej);
                if ~okj
                    ok = false;
                    msg = [msg, sprintf('[out %d] %s ', j, mj)]; %#ok<AGROW>
                end
            end
        else
            [ok, worst, msg] = compareValue(st.result, outs{1}, st.rtol);
        end
        Err{k} = worst;
        if strcmp(msg, 'skipped')
            Status{k} = 'skipped';
        elseif ok
            Status{k} = 'ok';
        else
            Status{k} = 'mismatch';
            Detail{k} = msg;
        end
    catch ME
        Status{k} = 'matlab-error';
        Detail{k} = ['compare: ' ME.message];
    end
    if opt.Verbose
        fprintf('%4d %-60s %s %s\n', Id{k}, callText, Status{k}, Detail{k});
    end
end

report.Title = data.title;
report.Rows = struct('Id', Id, 'Call', Call, 'Status', Status, 'Err', Err, 'Detail', Detail);
passed = ismember(Status, {'ok', 'error-expected', 'skipped'});
report.Bad = report.Rows(~passed);
report.Counts = struct();
kinds = unique(Status);
for k = 1:numel(kinds)
    report.Counts.(strrep(kinds{k}, '-', '_')) = sum(strcmp(Status, kinds{k}));
end
end

% ====================================================================== helpers

function c = asCell(x)
if isempty(x)
    c = {};
elseif iscell(x)
    c = x(:).';
elseif isstruct(x)
    c = num2cell(x(:).');
else
    c = num2cell(x(:).');
end
end

function tf = isResultNone(st)
tf = isstruct(st.result) && isfield(st.result, 'none');
end

function s = firstLine(ME)
s = strtok(ME.message, newline);
end

function name = mapName(pyName, kind, nameMap)
if isfield(nameMap, pyName)
    name = nameMap.(pyName);
    return;
end
parts = strsplit(pyName, '_');
parts = parts(~cellfun(@isempty, parts));
for i = 1:numel(parts)
    if strcmp(kind, 'property') || i > 1
        parts{i} = [upper(parts{i}(1)) parts{i}(2:end)];
    end
end
name = [parts{:}];
end

function s = describe(st)
if strcmp(st.kind, 'static')
    s = sprintf('%s.%s', st.cls, st.name);
else
    s = sprintf('#%d.%s', st.target.ref, st.name);
end
end

function obj = resolveRef(ref, results)
outs = results{ref.ref};
if isempty(outs)
    error('replay:badRef', 'Step %d produced no output.', ref.ref);
end
obj = outs{ref.item};
end

function args = decodeArgs(list, results)
items = asCell(list);
args = cell(1, numel(items));
for i = 1:numel(items)
    args{i} = decodeArg(items{i}, results);
end
end

function v = decodeArg(a, results)
if ~isstruct(a)
    v = a;          % plain JSON number / bool / string
elseif isfield(a, 'ref')
    v = resolveRef(a, results);
elseif isfield(a, 'array')
    v = decodeArray(a);
elseif isfield(a, 'none')
    v = [];
elseif isfield(a, 'bool')
    v = logical(a.bool);
elseif isfield(a, 'int')
    v = double(a.int);
elseif isfield(a, 'str')
    v = char(a.str);
elseif isfield(a, 'list')
    items = asCell(a.list);
    v = cell(1, numel(items));
    for i = 1:numel(items)
        v{i} = decodeArg(items{i}, results);
    end
else
    error('replay:badArg', 'Unknown argument encoding.');
end
end

function x = decodeArray(a)
bytes = matlab.net.base64decode(a.array);
if isempty(bytes)
    x = zeros(0, 1);
else
    x = typecast(uint8(bytes), 'double');
end
shape = double(a.shape(:).');
if isempty(shape)
    x = x(1);
elseif numel(shape) == 1
    x = reshape(x, shape(1), 1);
else
    x = reshape(x, shape);
end
end

% ================================================================== comparison

function [handled, ok, err, msg] = compareSpecial(st, outs, args, results)
%COMPARESPECIAL Invariant comparisons for results that are not unique (see PORTING_CONVENTIONS §6).
handled = true; ok = true; err = 0; msg = '';
signFree = {'join', 'union', 'meet', 'intersection', 'symmetric_difference', ...
    'get_standard_eigenspaces', 'get_generalized_eigenspaces', 'get_invariant_eigenspaces', ...
    'get_invariant_bivector_subspaces', 'get_eigenspaces'};
switch st.name
    case {'get_optimal_frame_isometry_matrix', 'get_optimal_frame_rotation_matrix', ...
            'get_optimal_frame_isometry_matrix_via_newton', 'get_optimal_frame_rotation_matrix_via_newton'}
        % optimal maps of frames need not be unique: compare optimality and metric isometry
        [ok, err, msg] = compareOptimalMap(decodeArray(st.result), outs{1}, args{1}, args{2}, ...
            contains(st.name, 'rotation'), st.rtol, targetMetric(st, results));
    case 'get_optimal_subspace_rotation_matrix'
        % minimal rotation taking one span onto the other: unique only for well-separated angles
        if isnumeric(args{1})
            A = args{1}; B = args{2}; M = targetMetric(st, results);
        else
            A = resolveRef(st.target, results).BasisMatrix; B = args{1}.BasisMatrix; M = [];
        end
        [ok, err, msg] = compareSubspaceRotation(decodeArray(st.result), outs{1}, A, B, st.rtol, M);
    case {'random_orthonormal_matrix', 'get_metric_orthogonal_basis'}
        % random streams differ / eigenvectors of repeated eigenvalues are not unique:
        % compare the metric Gram X'*M*X and the column span
        [ok, err, msg] = compareGramAndSpan(decodeArray(st.result), outs{1}, targetMetric(st, results), st.rtol);
    case 'get_optimal_basis_rotation_matrix'
        A = resolveRef(st.target, results).BasisMatrix;
        [ok, err, msg] = compareOptimalMap(decodeArray(st.result), outs{1}, A, args{1}.BasisMatrix, true, st.rtol, []);
    case 'align_bases'
        items = asCell(st.result.tuple);
        [ok, err, msg] = compareOptimalMap(decodeArray(items{2}), outs{2}, args{1}, args{2}, false, st.rtol, ...
            targetMetric(st, results));
        [ok1, e1, m1] = compareArray(norm(decodeArray(items{1}) - args{2}, 'fro'), norm(outs{1} - args{2}, 'fro'), st.rtol);
        ok = ok && ok1; err = max(err, e1); msg = [msg ' ' m1];
    case 'get_invariant_vector_subspaces'
        % multi-dimensional eigenspaces are split along an arbitrary basis: compare count and grades
        if ~isfield(st.result, 'list')
            handled = false;
            return;
        end
        items = asCell(st.result.list);
        ok = iscell(outs{1}) && numel(outs{1}) == numel(items);
        if ok
            for i = 1:numel(items)
                ok = ok && outs{1}{i}.SubspaceDimensions == items{i}.grade;
            end
        end
        if ~ok, msg = 'invariant vector subspaces differ in count or grade'; end
    case signFree
        SIGN_FREE(true);
        c = onCleanup(@() SIGN_FREE(false));
        if st.nout > 1
            handled = false;
        else
            [ok, err, msg] = compareValue(st.result, outs{1}, st.rtol);
        end
    otherwise
        handled = false;
end
end

function [ok, err, msg] = compareOptimalMap(Rp, Rm, A, B, proper, rtol, M)
%COMPAREOPTIMALMAP Equal maps, or: same objective ||R*A - B||_F, R of the same orthogonality
%   type as Python's (Euclidean or M-isometry; M = [] means Euclidean), proper when required.
n = size(Rm, 1);
ok = isequal(size(Rp), size(Rm));
msg = '';
err = 0;
if ~ok, msg = 'shape differs'; return; end
[same, errSame] = compareArray(Rp, Rm, rtol);
if same
    err = errSame;
    return;
end
if isempty(M), M = eye(n); end
fp = norm(Rp * A - B, 'fro');
fm = norm(Rm * A - B, 'fro');
err = abs(fp - fm) / max(1, fp);
[typeOk, defects] = sameOrthogonalityType(Rp, Rm, M);
ok = err <= max(rtol, 1e-10) && typeOk && (~proper || det(Rm) > 0);
if ~ok
    msg = sprintf('objective %.3g vs %.3g, %s, det %.3g vs %.3g', fp, fm, defects, det(Rp), det(Rm));
end
end

function r = effectiveRtol(st)
%EFFECTIVERTOL Relative tolerance of a step, loosened where conditioning limits accuracy.
%   acos/asin near 0 or pi/2 and square roots of small residuals lose half the digits
%   (~1e-8); reflections in subspaces spanned by nearly null vectors amplify rounding by
%   their condition number (up to ~1e6 in the recordings). The port reproduces the
%   well-conditioned inputs of these methods to 1e-14 (tests/*Test.m).
%   An angle of exactly 0 becomes acos(1 - m*eps) = sqrt(2*m*eps) if the cosine has an error of
%   m*eps. The largest such value in the recordings is 2e-7 (sylvester_04), so angles get 5e-7.
illConditioned = {'get_principal_angles', 'get_gap_distance', 'get_geodesic_distance', ...
    'get_min_principal_angle', 'get_max_principal_angle', 'reflect_in_subspace'};
r = st.rtol;
if any(strcmp(st.name, illConditioned))
    r = max(r, 1e-7);
end
if contains(st.name, 'principal_angle') || strcmp(st.name, 'get_geodesic_distance')
    r = max(r, 5e-7);
end
end

function [ok, err, msg] = compareSubspaceRotation(Rp, Rm, A, B, rtol, M)
%COMPARESUBSPACEROTATION Equal maps, or: a proper map of the same orthogonality type as
%   Python's that takes span(A) onto span(B).
n = size(Rm, 1);
msg = '';
ok = isequal(size(Rp), size(Rm));
err = 0;
if ~ok, msg = 'shape differs'; return; end
[same, errSame] = compareArray(Rp, Rm, rtol);
if same
    err = errSame;
    return;
end
if isempty(M), M = eye(n); end
[Qb, ~] = qr(B, 0);
RA = Rm * A;
spanDefect = norm(RA - Qb * (Qb.' * RA), 'fro') / max(1, norm(RA, 'fro'));
[typeOk, defects] = sameOrthogonalityType(Rp, Rm, M);
% with k < n columns the complement is free (non-Euclidean paths use frame Procrustes), so
% ||R - I|| is reported but not compared
ok = spanDefect <= 1e-9 && typeOk && det(Rm) > 0;
if ~ok
    msg = sprintf('span defect %.3g, %s, |R-I| %.3g vs %.3g', spanDefect, defects, ...
        norm(Rp - eye(n), 'fro'), norm(Rm - eye(n), 'fro'));
end
end

function [ok, defects] = sameOrthogonalityType(Rp, Rm, M)
%SAMEORTHOGONALITYTYPE Rm is Euclidean-orthogonal / an M-isometry whenever Rp is (Python's
%   non-Euclidean paths fall back to Euclidean Procrustes for frames with k < n columns).
n = size(Rm, 1);
tol = 1e-12 * max(1, n);
euc = @(R) norm(R.' * R - eye(n), 'fro') / max(1, norm(R, 'fro'))^2;
met = @(R) norm(R.' * M * R - M, 'fro') / (max(1, norm(M, 'fro')) * max(1, norm(R, 'fro'))^2);
eP = euc(Rp); eM = euc(Rm); mP = met(Rp); mM = met(Rm);
ok = (eP > tol || eM <= tol) && (mP > tol || mM <= tol) && (eM <= tol || mM <= tol);
defects = sprintf('orthogonality %.3g/%.3g, isometry %.3g/%.3g (python/matlab)', eP, eM, mP, mM);
end

function [ok, err, msg] = compareGramAndSpan(Xp, Xm, M, rtol)
%COMPAREGRAMANDSPAN Equal matrices, or: equal metric Gram X'*M*X and equal column span.
msg = '';
ok = isequal(size(Xp), size(Xm));
err = 0;
if ~ok, msg = 'shape differs'; return; end
[same, errSame] = compareArray(Xp, Xm, rtol);
if same
    err = errSame;
    return;
end
n = size(Xm, 1);
if isempty(M), M = eye(n); end
Gp = Xp.' * M * Xp; Gm = Xm.' * M * Xm;
err = norm(Gp - Gm, 'fro') / max(1, norm(Gp, 'fro'));
Qp = orth(Xp); Qm = orth(Xm);
spanDefect = norm(Qm - Qp * (Qp.' * Qm), 'fro');
ok = err <= max(rtol, 1e-10) && size(Qp, 2) == size(Qm, 2) && spanDefect <= 1e-9;
if ~ok
    msg = sprintf('Gram err %.3g, span defect %.3g, rank %d vs %d', err, spanDefect, size(Qp, 2), size(Qm, 2));
end
end

function M = targetMetric(st, results)
%TARGETMETRIC Metric matrix of the step's target space ([] for Euclidean / Grassmann spaces).
M = [];
if strcmp(st.kind, 'method')
    obj = resolveRef(st.target, results);
    if ~isprop(obj, 'MetricMatrix') && isprop(obj, 'BaseSpace')
        obj = obj.BaseSpace;
    end
    if isprop(obj, 'MetricMatrix') && ~(isprop(obj, 'IsEuclidean') && obj.IsEuclidean)
        M = obj.MetricMatrix;
    end
end
end

function v = SIGN_FREE(set)
%SIGN_FREE Flag: compare blades up to their sign (orientation chosen by an SVD sign).
persistent flag
if isempty(flag), flag = false; end
if nargin >= 1, flag = set; end
v = flag;
end

function [ok, err, msg] = compareValue(py, m, rtol)
ok = true; err = 0; msg = '';
if isfield(py, 'unsupported')
    msg = 'skipped';
    return;
end
if isfield(py, 'object')
    [ok, err, msg] = compareObject(py, m, rtol);
elseif isfield(py, 'array')
    [ok, err, msg] = compareArray(decodeArray(py), m, rtol);
elseif isfield(py, 'bool')
    ok = (islogical(m) || isnumeric(m)) && isscalar(m) && logical(m) == logical(py.bool);
    if ~ok, msg = sprintf('bool %d vs %s', py.bool, valueText(m)); end
elseif isfield(py, 'int')
    ok = isnumeric(m) && isscalar(m) && double(m) == double(py.int);
    if ~ok, msg = sprintf('int %d vs %s', py.int, valueText(m)); end
elseif isfield(py, 'str')
    ok = (ischar(m) || isstring(m)) && strcmp(char(m), char(py.str));
    if ~ok, msg = sprintf('text ''%s'' vs ''%s''', py.str, valueText(m)); end
elseif isfield(py, 'complex')
    parts = asCell(py.complex);
    z = complex(decodeArray(parts{1}), decodeArray(parts{2}));
    err = abs(double(m) - z) / max(1, abs(z));
    ok = err <= rtol;
    if ~ok, msg = sprintf('complex err %.3g', err); end
elseif isfield(py, 'none')
    ok = isempty(m);
    if ~ok, msg = 'expected empty (None)'; end
elseif isfield(py, 'emptylist') || isfield(py, 'emptydict')
    ok = isempty(m);
    if ~ok, msg = 'expected empty list'; end
elseif isfield(py, 'list')
    items = asCell(py.list);
    if ~iscell(m) || numel(m) ~= numel(items)
        ok = false; msg = sprintf('list of %d vs %s', numel(items), class(m));
        return;
    end
    for i = 1:numel(items)
        [oki, ei, mi] = compareValue(items{i}, m{i}, rtol);
        err = max(err, ei);
        if ~oki, ok = false; msg = [msg, sprintf('[%d] %s ', i, mi)]; %#ok<AGROW>
        end
    end
elseif isfield(py, 'eigdict')
    [ok, err, msg] = compareEigDict(asCell(py.eigdict), m, rtol);
elseif isfield(py, 'bladedict')
    [ok, err, msg] = compareBladeDict(asCell(py.bladedict), m, rtol);
else
    msg = 'skipped';
end
end

function [ok, err, msg] = compareArray(p, m, rtol)
ok = true; err = 0; msg = '';
if ~(isnumeric(m) || islogical(m))
    ok = false; msg = ['expected numeric, got ' class(m)];
    return;
end
m = double(m);
if isempty(p) || isempty(m)
    ok = isempty(p) && isempty(m);
    if ok && size(p, 1) ~= size(m, 1) && ~(isvector(p) || isvector(m))
        ok = false;
    end
    if ~ok, msg = sprintf('empty shape %s vs %s', mat2str(size(p)), mat2str(size(m))); end
    return;
end
if ~isequal(size(p), size(m))
    if isvector(p) && isvector(m) && numel(p) == numel(m)
        m = reshape(m, size(p));
    else
        ok = false; msg = sprintf('shape %s vs %s', mat2str(size(p)), mat2str(size(m)));
        return;
    end
end
if ~isreal(m)
    if max(abs(imag(m(:)))) > 0
        ok = false; msg = 'complex result'; return;
    end
    m = real(m);
end
pn = isnan(p); mn = isnan(m);
if ~isequal(pn, mn)
    ok = false; msg = 'NaN pattern differs'; return;
end
pi_ = isinf(p); mi = isinf(m);
if ~isequal(pi_, mi) || any(p(pi_) ~= m(mi))
    ok = false; msg = 'Inf pattern differs'; return;
end
fin = isfinite(p);
if any(fin(:))
    scale = max(1, max(abs(p(fin))));
    err = max(abs(p(fin) - m(fin))) / scale;
end
ok = err <= rtol;
if ~ok, msg = sprintf('rel err %.3g', err); end
end

function [ok, err, msg] = compareObject(py, m, rtol)
ok = true; err = 0; msg = '';
switch py.object
    case 'subspace'
        if ~isprop(m, 'SubspaceDimensions')
            ok = false; msg = ['expected subspace, got ' class(m)]; return;
        end
        if m.SubspaceDimensions ~= py.grade
            ok = false; msg = sprintf('grade %d vs %d', py.grade, m.SubspaceDimensions); return;
        end
        pl = pluckerOf(m.BasisMatrix, m.Weight);
        [ok, err, msg] = compareArray(decodeArray(py.plucker), pl, rtol);
        if ~ok && SIGN_FREE()
            [ok, err, msg] = compareArray(decodeArray(py.plucker), -pl, rtol);
        end
        if ~ok, msg = ['plucker ' msg]; end
    case 'bivector'
        if ~isprop(m, 'CoefficientsMatrix')
            ok = false; msg = ['expected bivector, got ' class(m)]; return;
        end
        [ok, err, msg] = compareArray(decodeArray(py.coefficients), m.CoefficientsMatrix, rtol);
    case 'similitude'
        if ~isprop(m, 'ScalingFactor')
            ok = false; msg = ['expected similitude, got ' class(m)]; return;
        end
        [ok1, e1, m1] = compareArray(decodeArray(py.matrix), m.getSimilarityMatrix(), rtol);
        [ok2, e2, m2] = compareArray(decodeArray(py.scale), m.ScalingFactor, rtol);
        ok = ok1 && ok2; err = max(e1, e2); msg = [m1 ' ' m2];
    case 'space'
        if ~isprop(m, 'Dimensions')
            ok = false; msg = ['expected space, got ' class(m)]; return;
        end
        if isprop(m, 'MetricMatrix')
            M = m.MetricMatrix;
        else
            M = m.getMetricMatrix();
        end
        ok = m.Dimensions == py.dims;
        [ok2, err, msg] = compareArray(decodeArray(py.metric), M, rtol);
        ok = ok && ok2;
end
end

function c = pluckerOf(B, w)
[n, k] = size(B);
if k == 0
    c = w;
    return;
end
idx = nchoosek(1:n, k);
c = zeros(size(idx, 1), 1);
for r = 1:size(idx, 1)
    c(r) = w * det(B(idx(r, :), :));
end
end

function [ok, err, msg] = compareEigDict(items, m, rtol)
ok = true; err = 0; msg = '';
if ~isstruct(m) || numel(m) ~= numel(items)
    ok = false; msg = sprintf('eigenspaces: %d vs %d', numel(items), numel(m)); return;
end
used = false(1, numel(m));
mk = [m.Eigenvalue];
for i = 1:numel(items)
    parts = asCell(items{i}.key);
    z = complex(decodeArray(parts{1}), decodeArray(parts{2}));
    d = abs(mk - z); d(used) = Inf;
    [dmin, j] = min(d);
    if dmin > 1e-6 * max(1, abs(z))
        ok = false; msg = [msg, sprintf('eigenvalue %s not found ', num2str(z))]; %#ok<AGROW>
        continue;
    end
    used(j) = true;
    [oki, ei, mi] = compareValue(items{i}.value, m(j).Subspace, rtol);
    err = max(err, ei);
    if ~oki, ok = false; msg = [msg, 'eigenspace ', mi, ' ']; %#ok<AGROW>
    end
end
end

function [ok, err, msg] = compareBladeDict(items, m, rtol)
ok = true; err = 0; msg = '';
if ~isstruct(m) || numel(m) ~= numel(items)
    ok = false; msg = sprintf('blade terms: %d vs %d', numel(items), numel(m)); return;
end
keys = arrayfun(@(s) mat2str(s.Indices(:).'), m, 'UniformOutput', false);
for i = 1:numel(items)
    key = mat2str(double(items{i}.indices(:).'));
    j = find(strcmp(keys, key), 1);
    if isempty(j)
        ok = false; msg = [msg, 'missing ', key, ' ']; %#ok<AGROW>
        continue;
    end
    [oki, ei] = compareArray(decodeArray(items{i}.value), m(j).Value, rtol);
    err = max(err, ei);
    if ~oki, ok = false; msg = [msg, 'value ', key, ' ']; %#ok<AGROW>
    end
end
end

function s = valueText(m)
try
    s = mat2str(m);
catch
    s = class(m);
end
end
