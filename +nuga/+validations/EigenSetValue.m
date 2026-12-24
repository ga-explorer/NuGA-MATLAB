classdef EigenSetValue < nuga.validations.OracleValue
    %EIGENSETVALUE A set of eigenvalues with eigenspaces (port of harness.EigenSetValue).
    %   An actual eigenvalue matches the closest truth eigenvalue (or its conjugate) within
    %   MATCH_TOLERANCE; spurious or missing eigenvalues and eigenspace dimension mismatches are
    %   structural (soft, i.e. ambiguous, when the truth entry is ambiguous).

    properties (Constant)
        MATCH_TOLERANCE = 1e-6
    end

    properties (SetAccess = protected)
        Entries     % 1 x k cell of nuga.validations.EigenEntry
    end

    methods
        function obj = EigenSetValue(entries)
            %EIGENSETVALUE EigenSetValue(entries) with entries a cell array of EigenEntry.
            obj.Entries = entries;
        end

        function [best, distance] = match(obj, lam)
            %MATCH 1-based index of the entry closest to lam (0 when beyond MATCH_TOLERANCE) and the distance.
            best = 0;
            distance = Inf;
            for t = 1:numel(obj.Entries)
                d = nuga.validations.EigenSetValue.eigenvalueDistance(lam, obj.Entries{t}.Lam);
                if d < distance
                    distance = d;
                    best = t;
                end
            end
            if ~(distance <= nuga.validations.EigenSetValue.MATCH_TOLERANCE)
                best = 0;
            end
        end

        function s = compare(obj, actual)
            %COMPARE Largest eigenvalue / eigenspace error; first hard (else soft) structural message.
            if ~isa(actual, 'nuga.validations.EigenSetValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            err = 0.0;
            hard = [];
            soft = [];
            matched = false(1, numel(obj.Entries));
            for k = 1:numel(actual.Entries)
                entry = actual.Entries{k};
                [t, d] = obj.match(entry.Lam);
                if t < 1
                    if isempty(hard)
                        hard = sprintf('spurious eigenvalue %s', nuga.validations.DD.describe(entry.Lam, true));
                    end
                    continue;
                end
                matched(t) = true;
                err = max(err, d);
                truth = obj.Entries{t};
                if entry.Basis.orthonormalize().Columns ~= truth.Basis.Columns
                    message = sprintf('eigenspace of %s has dimension %d, expected %d', ...
                        nuga.validations.DD.describe(truth.Lam, true), entry.Basis.Columns, truth.Basis.Columns);
                    if truth.Ambiguous
                        if isempty(soft), soft = message; end
                    else
                        if isempty(hard), hard = message; end
                    end
                    continue;
                end
                err = max(err, nuga.validations.DDMatrix.spanDistance(entry.Basis, truth.Basis));
            end
            for t = 1:numel(obj.Entries)
                if matched(t)
                    continue;
                end
                e = obj.Entries{t};
                message = sprintf('missing eigenvalue %s', nuga.validations.DD.describe(e.Lam, true));
                if e.Ambiguous
                    if isempty(soft), soft = message; end
                else
                    if isempty(hard), hard = message; end
                end
            end
            if ~isempty(hard)
                s = nuga.validations.Score(err, hard, false);
            else
                s = nuga.validations.Score(err, soft, ~isempty(soft));
            end
        end
    end

    methods (Static)
        function d = eigenvalueDistance(actual, truth)
            %EIGENVALUEDISTANCE min(|a - t|, |a - conj(t)|) / max(1, |t|) as a double.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            d1 = nuga.validations.DD.absDouble(actual - truth);
            d2 = nuga.validations.DD.absDouble(actual - conj(truth));
            d = min(d1, d2) / max(1.0, nuga.validations.DD.absDouble(truth));
        end
    end
end
