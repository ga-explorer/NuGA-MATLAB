classdef FormTest < CaseReplayTestCase
    %FORMTEST Bilinear forms: identities in regular and degenerate metrics, rank and signature with units, principal axes and modes.
    %   The shared values of all ports are in OutermorphismTest.

    methods (Test)
        function valuesAndParts(tc)
            tc.seed(1);
            C = @nuga.CanonicalQuadraticSpace.fromSignature; form = nuga.forms.BilinearForm();
            small = nuga.EuclideanQuadraticSpace.euclidean(3);
            for s = {nuga.EuclideanQuadraticSpace.euclidean(4), C(3, 0, 1), nuga.WittQuadraticSpace.witt(3, 1)}
                x1 = s{1}; B = @(m) nuga.forms.BilinearForm(x1, m);
                a = B(randn(4)); b = B(randn(4)); x = randn(4, 1); y = randn(4, 1);
                tc.near(a.evaluate(x, y), x.' * a.Matrix * y, 'value');
                tc.near(evaluate(a.', x, y), a.evaluate(y, x), 'transpose');
                tc.near(a.quadratic([x, y]), diag(a.symmetricPart().evaluate([x, y])).', 'quadratic form');
                tc.near(evaluate(2 * a - b / 4 + -a, x, y), a.evaluate(x, y) - b.evaluate(x, y) / 4, 'arithmetic');
                tc.near(getfield(a.symmetricPart() + a.skewPart(), 'Matrix'), a.Matrix, 'parts'); %#ok<GFLD>
                tc.verifyTrue(isSymmetric(a.symmetricPart()) && isSkew(a.skewPart()) && ~a.isSymmetric() && ~a.isSkew(), 'parts');
                tc.near(evaluate(form.fromMetric(x1), x, y), x1.innerProduct(x, y), 'metric');

                f = nuga.outermorphisms.Outermorphism(small, x1, randn(4, 3)); p = a.pullBack(f);
                u = small.subspace(randn(3, 2), 1.5); v = small.subspace(randn(3, 2));
                tc.near(p.evaluate(x(1:3), y(1:3)), a.evaluate(f * x(1:3), f * y(1:3)), 'pull back');
                tc.near(p.evaluateBlades(u, v), a.evaluateBlades(f * u, f * v), 'blades');
                tc.near(evaluateBlades(form.fromMetric(small), u, u), u.magnitude() ^ 2, 'area');
                tc.verifyTrue(a.evaluateBlades(f * u, x1.subspace(x)) == 0, 'grades');
                c = a.orthogonalComplement(f * u);
                tc.verifyTrue(c.Grade == 2 && norm(a.evaluate(getfield(f * u, 'BasisMatrix'), c.BasisMatrix)) < 1e-12, 'complement'); %#ok<GFLD>
                if x1.IsDegenerate
                    tc.checkError(@() a.toOperator(), 'degenerate metric');
                else
                    tc.near(x1.innerProduct(x, a.toOperator() * y), a.evaluate(x, y), 'operator');
                    tc.near(getfield(form.fromOperator(a.toOperator()), 'Matrix'), a.Matrix, 'operator'); %#ok<GFLD>
                    tc.near(getfield(form.fromBivector(a.toBivector()), 'Matrix'), getfield(a.skewPart(), 'Matrix'), 'bivector'); %#ok<GFLD>
                end
                g = a.toQuadraticSpace();
                tc.near(g.innerProduct(x, y), evaluate(a.symmetricPart(), x, y), 'space');
                tc.checkError(@() B(randn(3, 4)), 'size');
                tc.checkError(@() a.evaluate(ones(3, 1), y), 'size');
            end
        end

        function rankAndSignature(tc)
            tc.seed(2);
            for scale = [1, 1e6]
                s = nuga.EuclideanQuadraticSpace.euclidean(5); D = diag([1, scale, 1 / scale, 1, scale]);
                [Q, ~] = qr(randn(5));
                b = nuga.forms.BilinearForm(s, D * Q * diag([2 1 -3 0 0]) * Q.' * D);
                [p, q, r] = b.signature();
                tc.verifyTrue(isequal([p, q, r], [2 1 2]) && b.Rank == 3 && b.IsDegenerate && b.isIndefinite(), 'signature');
                n = b.radical();
                tc.verifyTrue(n.Grade == 2 && norm(D * b.Matrix * n.BasisMatrix) < 1e-8 * norm(D * b.Matrix), 'radical');
                A = randn(5); k = nuga.forms.BilinearForm(s, A - A.');
                tc.verifyTrue(k.Rank == 4 && getfield(k.radical(), 'Grade') == 1, 'skew form'); %#ok<GFLD>
                d = nuga.forms.BilinearForm(s, D * (A * A.' + eye(5)) * D);
                tc.verifyTrue(d.isPositiveDefinite() && d.isPositiveSemidefinite() && ~isPositiveSemidefinite(-d), 'positive definite');
                tc.verifyTrue(getfield(d.radical(), 'Grade') == 0, 'radical'); %#ok<GFLD>
                zero = nuga.forms.BilinearForm(s, zeros(5));
                tc.verifyTrue(isequal(zero.signature(), [0 0 5]), 'zero form');
            end
        end

        function principalAxesAndModes(tc)
            tc.seed(3);
            P = @() tc.positive(4); s = nuga.SylvesterQuadraticSpace.sylvester(P()); B = @(m) nuga.forms.BilinearForm(s, m);
            k = B(P()); m = B(P());
            for second = {[], m}
                a = k.principalAxes(second{1}); V = a.Vectors; M = s.MetricMatrix;
                if ~isempty(second{1}), M = m.Matrix; end
                tc.near(V.' * M * V, eye(4), 'orthonormal'); tc.near(V.' * k.Matrix * V, diag(a.Values), 'values');
                tc.verifyTrue(issorted(a.Values), 'order'); tc.near(getfield(a.toForm(), 'Matrix'), k.Matrix, 'form'); %#ok<GFLD>
            end
            tc.near(a.Values, sort(real(eig(m.Matrix \ k.Matrix))), 'modes');
            tc.checkError(@() a.subspace(4, 2), 'axes');
            tc.checkError(@() principalAxes(B(randn(4))), 'not symmetric');
            tc.checkError(@() k.principalAxes(-m), 'not positive');
            g = nuga.CanonicalQuadraticSpace.minkowski(4);
            tc.checkError(@() principalAxes(nuga.forms.BilinearForm(g, eye(4))), 'indefinite metric');

            b = B(randn(4)); R = inv(chol(s.MetricMatrix)); gap = @(c) norm(R.' * (c.Matrix - b.Matrix) * R, 'fro');
            best = b.nearestPositive();
            tc.verifyTrue(best.isPositiveSemidefinite(), 'positive');
            for i = 1:100
                A = 0.3 * rand() * randn(4); other = nearestPositive(B(best.Matrix + A + A.'));
                tc.verifyTrue(gap(other) >= gap(best) - 1e-12, 'nearest');
            end
            limited = principalAxes(b.nearestPositive(0.5));
            tc.near(limited.Values(1), 0.5, 'limit');
            tc.near(getfield(k.nearestPositive(), 'Matrix'), k.Matrix, 'unchanged'); %#ok<GFLD>
        end
    end

    methods
        function near(tc, a, b, label)
            %NEAR The difference of two arrays relative to their size.
            e = norm(a(:) - b(:)) / max([norm(a(:)), norm(b(:)), 1e-300]);
            tc.verifyTrue(e <= 1e-10, sprintf('%s: difference %.2e', label, e));
        end
    end

    methods (Static)
        function M = positive(n), A = randn(n); M = A * A.' + 0.1 * eye(n); M = 0.5 * (M + M.'); end
    end
end
