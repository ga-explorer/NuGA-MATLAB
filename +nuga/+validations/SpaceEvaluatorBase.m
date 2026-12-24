classdef SpaceEvaluatorBase < nuga.validations.EvaluatorBase
    %SPACEEVALUATORBASE An evaluator bound to one named space; results carry the space name as their note.
    %   Port of validations/canonical_spaces.py SpaceEvaluatorBase, the base of the per-space
    %   canonical, Sylvester and Witt evaluators.
    %
    %   e = nuga.validations.SpaceEvaluatorBase(space, spaceName, trials = 1000, seed = 42, verbose = false)
    %
    %   Porting note: Reference (a nuga.validations.ReferenceMetricContext) is declared here
    %   once and set by the family bases (CanonicalEvaluatorBase, SylvesterEvaluatorBase,
    %   WittEvaluatorBase); Python declares it in each of them. MATLAB cannot declare a
    %   property in two classes of one hierarchy.

    properties (SetAccess = protected)
        Space           % the space under test
        SpaceName       % its name (the note of every result)
        Reference = []  % nuga.validations.ReferenceMetricContext (set by the family bases)
    end

    properties (Dependent)
        N               % Dimensions
    end

    methods
        function obj = SpaceEvaluatorBase(space, spaceName, trials, seed, verbose)
            %SPACEEVALUATORBASE SpaceEvaluatorBase(space, spaceName, trials = 1000, seed = 42, verbose = false)
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            if nargin < 5 || isempty(verbose), verbose = false; end
            obj@nuga.validations.EvaluatorBase(space.Dimensions, trials, seed, verbose);
            obj.Space = space;
            obj.SpaceName = char(spaceName);
        end

        function n = get.N(obj)
            n = obj.Dimensions;
        end

        function result = printResults(obj, testName, stats, note)
            %PRINTRESULTS Record a benchmark line; the note defaults to the space name.
            if nargin < 4 || isempty(note)
                note = obj.SpaceName;
            end
            result = printResults@nuga.validations.EvaluatorBase(obj, testName, stats, note);
        end
    end
end
