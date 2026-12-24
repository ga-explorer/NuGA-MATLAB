classdef EuclideanValidations
    %EUCLIDEANVALIDATIONS Geometric-algebra identities of blades (subspaces) in Euclidean space.
    %   Port of validations/euclidean_validations.py (C# Validations/EuclideanValidations.cs,
    %   FluentAssertions checks). Every x.Should().BeTrue(msg) / BeApproximately(v, tol, msg)
    %   becomes check / checkApprox, which raise nuga:AssertionError with the C# message. As in
    %   C#, all checks draw from one shared random source (RandomGenerator = new Random(10)):
    %   randomGenerator() returns it and resetRandom(seed) replaces it (Python's module global
    %   random_generator, a persistent variable here).
    %
    %   nuga.validations.EuclideanValidations.validateAll(2, 12, 10)     % raises on the first failure
    %   list = nuga.validations.EuclideanValidations.ALL_VALIDATIONS();  % cell of @(space) checks

    % ================================================================== shared random source
    methods (Static)
        function r = randomGenerator(newGenerator)
            %RANDOMGENERATOR The shared nuga.validations.CsRandom (created with seed 10 on first use).
            %   randomGenerator(g) replaces it (used by resetRandom).
            persistent current
            if nargin >= 1
                current = newGenerator;
            end
            if isempty(current)
                current = nuga.validations.CsRandom(10);
            end
            r = current;
        end

        function resetRandom(seed)
            %RESETRANDOM Restore the shared random source: CsRandom(seed), seed = 10 by default.
            if nargin < 1 || isempty(seed), seed = 10; end
            nuga.validations.EuclideanValidations.randomGenerator(nuga.validations.CsRandom(seed));
        end

        % ============================================================== assertions
        function check(condition, message)
            %CHECK Raise nuga:AssertionError(message) unless condition is true.
            if nargin < 2, message = ''; end
            if ~nuga.validations.EuclideanValidations.truth(condition)
                if isempty(message)
                    message = 'Expected condition to be true.';
                end
                error('nuga:AssertionError', '%s', message);
            end
        end

        function checkApprox(actual, expected, tolerance, message)
            %CHECKAPPROX Raise nuga:AssertionError unless |actual - expected| <= tolerance.
            if nargin < 4, message = ''; end
            a = double(actual);
            e = double(expected);
            if ~(abs(a - e) <= tolerance)
                r = @nuga.PlaneExponential.pyFloatRepr;
                error('nuga:AssertionError', '%s (expected %s +/- %s, got %s)', message, r(e), ...
                    r(double(tolerance)), r(a));
            end
        end

        function checkEqual(actual, expected, message)
            %CHECKEQUAL Raise nuga:AssertionError unless actual equals expected (isequal).
            if nargin < 3, message = ''; end
            if ~isequal(actual, expected)
                r = @nuga.validations.EuclideanValidations.reprValue;
                error('nuga:AssertionError', '%s (expected %s, got %s)', message, r(expected), r(actual));
            end
        end

        function space = getSpace(n)
            %GETSPACE nuga.EuclideanQuadraticSpace.euclidean(n).
            space = nuga.EuclideanQuadraticSpace.euclidean(n);
        end
    end

    methods (Static, Hidden)
        function g = rng()
            %RNG The RandStream of the shared random source (Python _rng).
            g = nuga.validations.EuclideanValidations.randomGenerator().Generator;
        end

        function tf = isIsometry(m, tol)
            %ISISOMETRY Math.NET-extension IsIsometry: orthonormal columns (Q'Q = I) within tol.
            m = double(m);
            d = abs(m' * m - eye(size(m, 2)));
            tf = max([0; d(:)]) <= tol;
        end

        function s = randSub(space, grade, lo, hi)
            %RANDSUB space.randomSubspace(grade, shared RNG, lo, hi).
            s = space.randomSubspace(grade, nuga.validations.EuclideanValidations.rng(), lo, hi);
        end

        function tf = truth(condition)
            %TRUTH Python bool(condition) for a logical or numeric scalar ([] is false).
            if isempty(condition)
                tf = false;
            else
                tf = logical(condition);
                tf = all(tf(:));
            end
        end

        function s = reprValue(x)
            %REPRVALUE Python repr of the values compared by checkEqual (integers, booleans, shapes, text).
            if ischar(x) || isstring(x)
                s = sprintf('''%s''', char(x));
            elseif islogical(x) && isscalar(x)
                if x, s = 'True'; else, s = 'False'; end
            elseif isnumeric(x) && isscalar(x)
                if x == fix(x) && abs(x) < 1e15
                    s = sprintf('%d', x);
                else
                    s = nuga.PlaneExponential.pyFloatRepr(double(x));
                end
            elseif isnumeric(x) && isvector(x)
                parts = arrayfun(@(v) sprintf('%d', v), x, 'UniformOutput', false);
                s = ['(' strjoin(parts, ', ') ')'];
            else
                s = mat2str(x);
            end
        end
    end

    % ================================================================== validations
    methods (Static)
        function outerProductValidations(space)
            %OUTERPRODUCTVALIDATIONS 1. Random blades and the outer product (antisymmetry, associativity).
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            for grade = 0:n
                for k = 1:10
                    blade = V.randSub(space, grade, 2.5, 2.5);
                    V.checkEqual(blade.Grade, grade);
                    V.checkEqual(blade.SubspaceDimensions, grade);
                    V.checkEqual(blade.SpaceDimensions, n);
                    V.checkApprox(blade.Weight, 2.5, 1e-8);
                    V.check(V.isIsometry(blade.getBasisMatrix(), 1e-8));
                    V.check(blade.negative().isNegativeSubspace(blade));
                end
            end
            for ga = 0:n
                a = V.randSub(space, ga, -2.5, 2.5);
                for gb = 0:(n - ga)
                    b = V.randSub(space, gb, -2.5, 2.5);
                    r1 = a.gaOp(b);
                    r2 = b.gaOp(a);
                    if mod(ga * gb, 2) == 0
                        expectedSign = 1;
                    else
                        expectedSign = -1;
                    end
                    V.checkEqual(r1.Grade, ga + gb);
                    V.checkEqual(r2.Grade, ga + gb);
                    V.check(r1.isSameSpan(r2));
                    V.checkApprox(r1.getRelativeScale(r2), expectedSign, 1e-8);
                    for gc = 0:(n - (ga + gb))
                        c = V.randSub(space, gc, -2.5, 2.5);
                        V.check(a.gaOp(b).gaOp(c).isSameSubspace(a.gaOp(b.gaOp(c))));
                    end
                end
            end
        end

        function fundamentalDualityValidations(space)
            %FUNDAMENTALDUALITYVALIDATIONS (A ^ B) _| C = A _| (B _| C).
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            for ga = 0:n
                a = V.randSub(space, ga, -2.5, 2.5);
                for gb = 0:n
                    b = V.randSub(space, gb, -2.5, 2.5);
                    for gc = 0:n
                        c = V.randSub(space, gc, -2.5, 2.5);
                        left = a.gaOp(b).gaLcp(c);
                        right = a.gaLcp(b.gaLcp(c));
                        if ga + gb > gc
                            V.check(left.isNearZero(), 'Expected zero when gA + gB > gC');
                            V.check(right.isNearZero(), 'Expected zero when gA + gB > gC');
                        else
                            V.check(left.isSameSubspace(right), sprintf(['Fundamental duality (A %s B) %s C = ' ...
                                'A %s (B %s C) failed for grades (%d,%d,%d) in %dD'], char(8743), char(8971), ...
                                char(8971), char(8971), ga, gb, gc, n));
                        end
                    end
                end
            end
        end

        function reversionInvolutionConjugateValidations(space)
            %REVERSIONINVOLUTIONCONJUGATEVALIDATIONS 2. Reverse, grade involution and Clifford conjugate signs.
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            tilde = char(732);
            hat = char(710);
            dagger = char(8224);
            for grade = 0:n
                for k = 1:5
                    blade = V.randSub(space, grade, -3.0, 3.0);
                    V.check(blade.gaReverse().gaReverse().isSameSubspace(blade), [tilde '(' tilde 'A) = A']);
                    V.check(blade.gaGradeInvolution().gaGradeInvolution().isSameSubspace(blade), ...
                        [hat '(' hat 'A) = A']);
                    reverseSign = V.pmOne(mod(floor(grade * (grade - 1) / 2), 2) == 0);
                    V.check(blade.gaReverse().isSameSubspace(blade.times(reverseSign)), ...
                        sprintf('%sA = (-1)^{k(k-1)/2} A must hold for grade-%d blades', tilde, grade));
                    involutionSign = V.pmOne(mod(grade, 2) == 0);
                    V.check(blade.gaGradeInvolution().isSameSubspace(blade.times(involutionSign)), ...
                        sprintf('%sA = (-1)^k A must hold for grade-%d blades', hat, grade));
                    conj1 = blade.gaCliffordConjugate();
                    conj2 = blade.gaReverse().gaGradeInvolution();
                    conj3 = blade.gaGradeInvolution().gaReverse();
                    V.check(conj1.isSameSubspace(conj2), ['A' dagger ' = ' hat '(' tilde 'A)']);
                    V.check(conj1.isSameSubspace(conj3), ['A' dagger ' = ' tilde '(' hat 'A)']);
                    cliffordSign = V.pmOne(mod(floor(grade * (grade + 1) / 2), 2) == 0);
                    V.check(conj1.isSameSubspace(blade.times(cliffordSign)), ...
                        sprintf('A%s = (-1)^{k(k+1)/2} A must hold for grade-%d blades', dagger, grade));
                end
            end
        end

        function vectorGeometricProductIdentitiesValidations(space)
            %VECTORGEOMETRICPRODUCTIDENTITIESVALIDATIONS 3. Products of vectors.
            V = nuga.validations.EuclideanValidations;
            for k = 1:20
                a = V.randSub(space, 1, -2.0, 2.0);
                b = V.randSub(space, 1, -2.0, 2.0);
                c = V.randSub(space, 1, -2.0, 2.0);
                dotAb = a.innerProduct(b);
                V.checkApprox(a.gaSp(b).Weight, dotAb, 1e-8, sprintf('%sa %s b%s%s = a %s b', char(10216), ...
                    char(8727), char(10217), char(8320), char(183)));
                V.checkApprox(a.gaLcp(b).Weight, dotAb, 1e-8, sprintf('a %s b = a %s b', char(8971), char(183)));
                V.checkApprox(a.gaRcp(b).Weight, dotAb, 1e-8, sprintf('a %s b = a %s b', char(8970), char(183)));
                V.checkApprox(a.gaFdp(b).Weight, dotAb, 1e-8, sprintf('a %s b = a %s b', char(8226), char(183)));
                V.check(a.gaOp(b).isNegativeSubspace(b.gaOp(a)), sprintf('a %s b = -(b %s a)', char(8743), char(8743)));
                V.check(a.gaOp(a).isNearZero(), sprintf('a %s a = 0', char(8743)));
                lhs = a.gaLcp(b.gaOp(c));
                expected = space.vector(c.toVector() * dotAb - b.toVector() * a.innerProduct(c));
                V.check(lhs.isSameSubspace(expected), sprintf('a %s (b %s c) = (a%sb)c - (a%sc)b', char(8971), ...
                    char(8743), char(183), char(183)));
                V.check(a.gaLcp(a).isScalar(), sprintf('a %s a must yield a scalar', char(8971)));
                V.checkApprox(a.gaLcp(a).Weight, a.hermitianNormSquared(), 1e-8, ...
                    sprintf('a %s a = ||a||%s', char(8971), char(178)));
            end
        end

        function inverseNormDualityValidations(space)
            %INVERSENORMDUALITYVALIDATIONS 4. Inverse, norms and the Hodge dual.
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            inv1 = [char(8315) char(185)];
            sq = char(178);
            star = char(8727);
            for grade = 0:n
                for k = 1:5
                    blade = V.randSub(space, grade, 1.5, 3.0);
                    inverse = blade.gaInverse();
                    V.check(inverse.isSameSubspace(blade.gaReverse().divide(blade.magnitudeSquared())), ...
                        sprintf('A%s = %sA / ||A||%s', inv1, char(732), sq));
                    V.checkApprox(blade.gaSp(inverse).Weight, 1.0, 1e-6, ...
                        sprintf('%sA %s A%s%s%s = 1', char(10216), star, inv1, char(10217), char(8320)));
                    magSq = blade.magnitudeSquared();
                    V.checkApprox(blade.gaSp(blade.gaReverse()).Weight, magSq, 1e-8, ...
                        sprintf('||A||%s = %sA %sA%s%s', sq, char(10216), char(732), char(10217), char(8320)));
                    V.checkApprox(blade.hermitianNormSquared(), abs(magSq), 1e-8, ...
                        sprintf('||A||%s_H = ||A||%s in Euclidean space', sq, sq));
                    dual = blade.hodgeDual();
                    V.checkEqual(dual.Grade, n - grade, sprintf('grade(%sA) = n - grade(A)', star));
                    doubleDual = dual.hodgeDual();
                    if grade == 0 || grade == n
                        V.check(doubleDual.isSameSubspace(blade), ...
                            sprintf('%s(%sA) = A for scalars and pseudoscalars', star, star));
                    else
                        V.checkEqual(doubleDual.Grade, grade, ...
                            sprintf('%s(%sA) must restore the original grade', star, star));
                        V.check(doubleDual.isSameSpan(blade), ...
                            sprintf('%s(%sA) must span the same space as A', star, star));
                    end
                    if grade > 0 && grade < n
                        V.check(blade.isOrthogonalTo(dual), sprintf('A %s %sA', char(8869), star));
                    end
                end
            end
        end

        function projectionReflectionValidations(space)
            %PROJECTIONREFLECTIONVALIDATIONS 5. Projection, rejection and reflection of vectors.
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            for k = 1:15
                blade = V.randSub(space, V.randomGenerator().nextIn(1, n + 1), -2.0, 2.0);
                vector = V.randSub(space, 1, -2.0, 2.0).toVector();
                proj1 = blade.projectVector(vector);
                proj2 = blade.projectVector(proj1);
                V.checkApprox(norm(proj1 - proj2), 0.0, 1e-8, 'P(P(v)) = P(v)');
                rej = blade.rejectVector(vector);
                V.checkApprox(proj1' * rej, 0.0, 1e-8, sprintf('P(v) %s R(v) = 0', char(183)));
                V.checkApprox(norm(vector - (proj1 + rej)), 0.0, 1e-8, 'v = P(v) + R(v)');
                refl1 = blade.reflectVector(vector);
                refl2 = blade.reflectVector(refl1);
                V.checkApprox(norm(vector - refl2), 0.0, 1e-8, 'Ref(Ref(v)) = v');
                V.checkApprox(norm(refl1), norm(vector), 1e-8, '||Ref(v)|| = ||v||');
            end
        end

        function meetJoinGrassmannValidations(space)
            %MEETJOINGRASSMANNVALIDATIONS 6. Meet and join dimensions, containment and symmetry.
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            wedge = char(8743);
            vee = char(8744);
            sub = char(8838);
            for k = 1:30
                ga = V.randomGenerator().nextIn(0, n + 1);
                gb = V.randomGenerator().nextIn(0, n + 1);
                a = V.randSub(space, ga, -2.5, 2.5);
                b = V.randSub(space, gb, -2.5, 2.5);
                meet = a.meet(b);
                join = a.join(b);
                V.checkEqual(meet.Grade + join.Grade, ga + gb, ...
                    sprintf('dim(A %s B) + dim(A %s B) = dim(A) + dim(B)', wedge, vee));
                if meet.Grade > 0
                    V.check(a.contains(meet), sprintf('A %s B %s A', wedge, sub));
                    V.check(b.contains(meet), sprintf('A %s B %s B', wedge, sub));
                end
                if join.Grade > 0
                    V.check(join.contains(a), sprintf('A %s A %s B', sub, vee));
                    V.check(join.contains(b), sprintf('B %s A %s B', sub, vee));
                end
                V.check(meet.isSameSpan(b.meet(a)), sprintf('A %s B = B %s A up to span', wedge, wedge));
                V.check(join.isSameSpan(b.join(a)), sprintf('A %s B = B %s A up to span', vee, vee));
            end
        end

        function nestedSubspaceValidations(space)
            %NESTEDSUBSPACEVALIDATIONS 7. Meet, join and projection of nested subspaces.
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            for k = 1:10
                ga = V.randomGenerator().nextIn(1, n + 1);
                a = V.randSub(space, ga, -2.0, 2.0);
                gb = V.randomGenerator().nextIn(0, ga + 1);
                b = a.projectSubspace(V.randSub(space, gb, -2.0, 2.0));
                V.check(a.contains(b), sprintf('Proj_A(B) %s A', char(8838)));
                V.check(a.meet(b).isSameSpan(b), sprintf('If B %s A, then A %s B = B', char(8838), char(8743)));
                V.check(a.join(b).isSameSpan(a), sprintf('If B %s A, then A %s B = A', char(8838), char(8744)));
                V.check(a.projectSubspace(b).isSameSubspace(b), 'Proj_A(Proj_A(B)) = Proj_A(B)');
            end
        end

        function scalarMultiplicationValidations(space)
            %SCALARMULTIPLICATIONVALIDATIONS 8. Scalar homogeneity of the outer product and the left contraction.
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            for k = 1:10
                ga = V.randomGenerator().nextIn(0, n + 1);
                gb = V.randomGenerator().nextIn(0, n - ga + 1);
                a = V.randSub(space, ga, -2.0, 2.0);
                b = V.randSub(space, gb, -2.0, 2.0);
                s = V.randomGenerator().nextDouble() * 4.0 - 2.0;
                lhs = a.times(s).gaOp(b);
                V.check(lhs.isSameSubspace(a.gaOp(b.times(s))), sprintf('(sA) %s B = A %s (sB)', char(8743), char(8743)));
                V.check(lhs.isSameSubspace(a.gaOp(b).times(s)), sprintf('(sA) %s B = s(A %s B)', char(8743), char(8743)));
                if ga <= gb
                    V.check(a.times(s).gaLcp(b).isSameSubspace(a.gaLcp(b).times(s)), ...
                        sprintf('(sA) %s B = s(A %s B)', char(8971), char(8971)));
                end
            end
        end

        function fatDotSymmetryValidations(space)
            %FATDOTSYMMETRYVALIDATIONS 9. Grade of the fat dot product; equal to the scalar product for equal grades.
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            for k = 1:15
                ga = V.randomGenerator().nextIn(0, n + 1);
                gb = V.randomGenerator().nextIn(0, n + 1);
                a = V.randSub(space, ga, -2.0, 2.0);
                b = V.randSub(space, gb, -2.0, 2.0);
                fdp = a.gaFdp(b);
                V.checkEqual(fdp.Grade, abs(ga - gb), sprintf('grade(A %s B) = |grade(A) - grade(B)|', char(8226)));
                if ga == gb
                    V.check(fdp.isSameSubspace(a.gaSp(b)), sprintf('A %s B = A %s B for equal grades', ...
                        char(8226), char(8727)));
                end
            end
        end

        function bivectorExponentialValidations(space)
            %BIVECTOREXPONENTIALVALIDATIONS 10. exp of a 2-blade: scalar part cos(||B||), blade part of grade 2.
            V = nuga.validations.EuclideanValidations;
            if space.Dimensions < 2
                return;
            end
            for k = 1:10
                bivector = V.randSub(space, 2, -1.5, 1.5);
                bivector.squared();
                alpha = bivector.magnitude();
                [scalar, blade] = bivector.gaExp();
                V.checkApprox(scalar, cos(alpha), 1e-8, 'exp(B) scalar part must equal cos(||B||)');
                V.checkEqual(blade.Grade, 2, 'exp(B) blade part must retain bivector grade');
                if alpha < 0.00015
                    V.checkApprox(scalar, 1.0, 0.02, sprintf('exp(B) %s 1 for infinitesimal bivectors', char(8776)));
                    V.check(blade.isSameSubspace(bivector), sprintf('exp(B) %s 1 + B for infinitesimal bivectors', ...
                        char(8776)));
                end
            end
        end

        function contractionWithPseudoscalarValidations(space)
            %CONTRACTIONWITHPSEUDOSCALARVALIDATIONS 11. A _| I and I |_ A against the undual.
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            i = space.pseudoscalar();
            star = char(8727);
            for grade = 0:n
                blade = V.randSub(space, grade, -2.0, 2.0);
                dual = blade.gaUndual();
                lcp = blade.gaLcp(i);
                V.check(lcp.isSameSpan(dual), sprintf('A %s I = %sA', char(8971), star));
                rcp = i.gaRcp(blade);
                V.check(rcp.isSameSpan(dual), sprintf('I %s A = %sA', char(8970), star));
                if grade == 0 || grade == n
                    V.check(lcp.isSameSubspace(dual), sprintf('A %s I = %sA exactly for grade 0 and grade n', ...
                        char(8971), star));
                    V.check(rcp.isSameSubspace(dual), sprintf('I %s A = %sA exactly for grade 0 and grade n', ...
                        char(8970), star));
                end
            end
        end

        function normConsistencyValidations(space)
            %NORMCONSISTENCYVALIDATIONS 12. Magnitude, magnitude squared and Hermitian norm agree.
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            sq = char(178);
            for grade = 0:n
                for k = 1:5
                    blade = V.randSub(space, grade, -3.0, 3.0);
                    V.checkApprox(blade.magnitude(), sqrt(abs(blade.magnitudeSquared())), 1e-8, ...
                        sprintf('||A|| = %s|%sA %sA%s%s|', char(8730), char(10216), char(732), char(10217), char(8320)));
                    V.check(blade.hermitianNormSquared() >= 0.0, sprintf('||A||%s_H %s 0', sq, char(8805)));
                    V.checkApprox(blade.hermitianNormSquared(), blade.magnitudeSquared(), 1e-8, ...
                        sprintf('||A||%s_H = %sA %sA%s%s', sq, char(10216), char(732), char(10217), char(8320)));
                end
            end
        end

        function subspaceReflectionValidations(space)
            %SUBSPACEREFLECTIONVALIDATIONS 13. Reflecting twice in a mirror subspace is the identity.
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            for k = 1:10
                gMirror = V.randomGenerator().nextIn(1, n + 1);
                gTarget = V.randomGenerator().nextIn(0, n + 1);
                mirror = V.randSub(space, gMirror, -2.0, 2.0);
                target = V.randSub(space, gTarget, -2.0, 2.0);
                refl2 = mirror.reflectSubspace(mirror.reflectSubspace(target));
                V.check(refl2.isSameSubspace(target), 'Ref_M(Ref_M(A)) = A');
            end
        end

        function symmetricDifferenceValidations(space)
            %SYMMETRICDIFFERENCEVALIDATIONS 14. Symmetric difference against meet and join.
            V = nuga.validations.EuclideanValidations;
            n = space.Dimensions;
            for k = 1:10
                ga = V.randomGenerator().nextIn(0, n + 1);
                gb = V.randomGenerator().nextIn(0, n + 1);
                a = V.randSub(space, ga, -2.0, 2.0);
                b = V.randSub(space, gb, -2.0, 2.0);
                sym = a.symmetricDifference(b);
                meet = a.meet(b);
                join = a.join(b);
                V.check(sym.join(meet).isSameSpan(join), sprintf('%s(A,B) %s (A %s B) = A %s B', char(916), ...
                    char(8744), char(8743), char(8744)));
                V.check(sym.meet(meet).isNearZero(), sprintf('%s(A,B) %s (A %s B) = 0', char(916), char(8743), char(8743)));
            end
        end

        function list = ALL_VALIDATIONS()
            %ALL_VALIDATIONS The validations in the C# order (1 x 15 cell of @(space) function handles).
            list = {@nuga.validations.EuclideanValidations.outerProductValidations, ...
                @nuga.validations.EuclideanValidations.fundamentalDualityValidations, ...
                @nuga.validations.EuclideanValidations.reversionInvolutionConjugateValidations, ...
                @nuga.validations.EuclideanValidations.vectorGeometricProductIdentitiesValidations, ...
                @nuga.validations.EuclideanValidations.inverseNormDualityValidations, ...
                @nuga.validations.EuclideanValidations.projectionReflectionValidations, ...
                @nuga.validations.EuclideanValidations.meetJoinGrassmannValidations, ...
                @nuga.validations.EuclideanValidations.nestedSubspaceValidations, ...
                @nuga.validations.EuclideanValidations.scalarMultiplicationValidations, ...
                @nuga.validations.EuclideanValidations.fatDotSymmetryValidations, ...
                @nuga.validations.EuclideanValidations.bivectorExponentialValidations, ...
                @nuga.validations.EuclideanValidations.contractionWithPseudoscalarValidations, ...
                @nuga.validations.EuclideanValidations.normConsistencyValidations, ...
                @nuga.validations.EuclideanValidations.subspaceReflectionValidations, ...
                @nuga.validations.EuclideanValidations.symmetricDifferenceValidations};
        end

        function validateAll(minDim, maxDim, repeats, out)
            %VALIDATEALL C# ValidateAll: n = minDim..maxDim (2..12), every validation repeats (10) times; raises on the first failure.
            if nargin < 1 || isempty(minDim), minDim = 2; end
            if nargin < 2 || isempty(maxDim), maxDim = 12; end
            if nargin < 3 || isempty(repeats), repeats = 10; end
            if nargin < 4 || isempty(out), out = @(s) fprintf('%s\n', s); end
            list = nuga.validations.EuclideanValidations.ALL_VALIDATIONS();
            for n = minDim:maxDim
                out(sprintf('Validating %d-dimensions', n));
                space = nuga.validations.EuclideanValidations.getSpace(n);
                for r = 1:repeats
                    for k = 1:numel(list)
                        list{k}(space);
                    end
                end
                out('');
            end
        end
    end

    methods (Static, Hidden)
        function s = pmOne(positive)
            %PMONE 1.0 when positive is true, -1.0 otherwise.
            if positive
                s = 1.0;
            else
                s = -1.0;
            end
        end
    end
end
