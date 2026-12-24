classdef BladeSubspace
    %BLADESUBSPACE The subspace of a non-null blade A, with the metric of its algebra.
    %   s = nuga.algebra.BladeSubspace(blade)
    %     s.project(X)           (X . A^-1) . A
    %     s.reject(X)            X - project(X)
    %     s.reflect(X)           reflection in the subspace, which keeps its vectors
    %     s.versorProduct(X)     A X^ A^-1
    %     s.complement(X)        X . A
    %     s.contains(X, tol)     true if X lies in the algebra of the subspace
    %   (the dot is the left contraction). X can have N columns.
    %
    %   For blades of large grade or dimension the classes nuga.QuadraticSubspace and its
    %   relatives, which work with matrices, are faster.
    %
    %   See also nuga.algebra.Projector, nuga.algebra.Convert.

    properties (SetAccess = private)
        Blade           % the blade A
        BladeInverse    % A^-1
        Grade           % its grade
    end

    properties (Dependent)
        Algebra         % the nuga.algebra.GeometricAlgebra
    end

    methods
        function obj = BladeSubspace(blade)
            %BLADESUBSPACE BladeSubspace(blade); an error for zero or for a null blade.
            if ~blade.isKVector() || blade.isZero()
                error('nuga:ValueError', 'A subspace needs a non-zero blade.');
            end
            if ~(abs(blade.normSquared()) > 1e-14 * blade.enormSquared())
                error('nuga:ValueError', 'The blade is null, so it has no inverse and no orthogonal projection.');
            end
            obj.Blade = blade;
            obj.Grade = blade.grades();
            obj.BladeInverse = blade.versorInverse();
        end

        function ga = get.Algebra(obj), ga = obj.Blade.Algebra; end

        function Y = project(obj, X)
            %PROJECT (X . A^-1) . A.
            Y = X.lcp(obj.BladeInverse).lcp(obj.Blade);
        end

        function Y = reject(obj, X)
            %REJECT X - project(X).
            Y = X - obj.project(X);
        end

        function Y = reflect(obj, X)
            %REFLECT (-1)^(x(a+1)) A X A^-1 for each grade x: the reflection in the subspace.
            if mod(obj.Grade, 2) == 0
                X = X.gradeInvolution();
            end
            Y = obj.Blade.gp(X).gp(obj.BladeInverse);
        end

        function Y = versorProduct(obj, X)
            %VERSORPRODUCT A X^ A^-1 with the grade involution X^.
            Y = obj.Blade.gp(X.gradeInvolution()).gp(obj.BladeInverse);
        end

        function Y = complement(obj, X)
            %COMPLEMENT X . A.
            Y = X.lcp(obj.Blade);
        end

        function tf = contains(obj, X, tolerance)
            %CONTAINS True for each column of X in the algebra of the subspace, relative to its size.
            if nargin < 3, tolerance = 1e-10; end
            tf = enorm(obj.reject(X)) <= tolerance * X.enorm();
        end
    end
end
