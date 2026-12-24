classdef NumericalSupport < handle
    %NUMERICALSUPPORT The range of C (= range of L = C*M) at the relative threshold 1e-10, refined in DD (port of bivectors_oracle.NumericalSupport).
    %   Q is an orthonormal DD basis of the support, Rank its dimension (-1 when the refinement
    %   lost a direction: Python's marker, kept because 0 is a valid rank), Ambiguous marks a
    %   singular value ratio in [1e-14, 1e-7], and Projector is the M-orthogonal projector
    %   Q*G^-1*Q'*M when the support is non-degenerate ([] otherwise).

    properties (SetAccess = protected)
        Q
        Rank
        Ambiguous
        Projector
    end

    methods
        function obj = NumericalSupport(q, rank, ambiguous, projector)
            %NUMERICALSUPPORT NumericalSupport(q, rank, ambiguous, projector).
            obj.Q = q;
            obj.Rank = rank;
            obj.Ambiguous = logical(ambiguous);
            obj.Projector = projector;
        end
    end

    methods (Static)
        function s = of(c, metric)
            %OF The numerical support of the coefficient matrix c (DDMatrix) in the metric (DDMatrix).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = c.Rows;
            [u, sm, ~] = svd(c.toReal());
            sv = sm(sub2ind(size(sm), 1:min(size(sm)), 1:min(size(sm))));
            if isempty(sv)
                largest = 0.0;
            else
                largest = sv(1);
            end
            if ~(largest > 0.0)
                s = nuga.validations.NumericalSupport(nuga.validations.DDMatrix(n, 0), 0, false, ...
                    nuga.validations.DDMatrix(n, n));
                return;
            end
            rank = 0;
            ambiguous = false;
            for k = 1:numel(sv)
                ratio = sv(k) / largest;
                if ratio > 1e-10
                    rank = rank + 1;
                end
                if 1e-14 <= ratio && ratio <= 1e-7
                    ambiguous = true;
                end
            end
            q = nuga.validations.DDMatrix.fromReal(u(:, 1:rank)).orthonormalize();
            step = 0;
            while step < 2 && q.Columns == rank
                cq = c * (c.transpose() * q);
                q = cq.orthonormalize();
                step = step + 1;
            end
            projector = [];
            if q.Columns == rank
                gram = q.transpose() * (metric * q);
                singular = svd(gram.toReal());
                if isempty(singular) || (singular(1) > 0.0 && singular(end) / singular(1) > 1e-8)
                    if q.Columns
                        projector = q * gram.solve(q.transpose() * metric);
                    else
                        projector = nuga.validations.DDMatrix(n, n);
                    end
                end
            end
            if q.Columns == rank
                r = rank;
            else
                r = -1;
            end
            s = nuga.validations.NumericalSupport(q, r, ambiguous, projector);
        end
    end
end
